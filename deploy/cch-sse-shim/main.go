package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const (
	defaultListenAddr          = ":18081"
	defaultUpstreamBaseURL     = "http://sub2api:8080"
	defaultTerminalEOFTimeout  = 5 * time.Second
	defaultHeldTrailerMaxBytes = 2 << 20
)

type config struct {
	ListenAddr          string
	UpstreamBaseURL     *url.URL
	TerminalEOFTimeout  time.Duration
	HeldTrailerMaxBytes int
}

type proxyServer struct {
	cfg    config
	client *http.Client
}

func main() {
	cfg, err := loadConfig()
	if err != nil {
		log.Fatalf("config error: %v", err)
	}

	s := &proxyServer{
		cfg: cfg,
		client: &http.Client{
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				DialContext:           (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				ForceAttemptHTTP2:     true,
				MaxIdleConns:          100,
				IdleConnTimeout:       90 * time.Second,
				TLSHandshakeTimeout:   10 * time.Second,
				ExpectContinueTimeout: 1 * time.Second,
				DisableCompression:    true,
			},
			Timeout: 0,
		},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/", s.serveHTTP)

	log.Printf("cch-sse-shim listening on %s upstream=%s terminal_eof_timeout=%s", cfg.ListenAddr, cfg.UpstreamBaseURL.String(), cfg.TerminalEOFTimeout)
	if err := http.ListenAndServe(cfg.ListenAddr, mux); err != nil {
		log.Fatal(err)
	}
}

func (s *proxyServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.serveHTTP(w, r)
}

func loadConfig() (config, error) {
	listenAddr := strings.TrimSpace(os.Getenv("SHIM_LISTEN_ADDR"))
	if listenAddr == "" {
		listenAddr = defaultListenAddr
	}

	upstreamRaw := strings.TrimSpace(os.Getenv("SHIM_UPSTREAM_BASE_URL"))
	if upstreamRaw == "" {
		upstreamRaw = defaultUpstreamBaseURL
	}
	upstreamURL, err := url.Parse(upstreamRaw)
	if err != nil {
		return config{}, err
	}
	if upstreamURL.Scheme == "" || upstreamURL.Host == "" {
		return config{}, fmt.Errorf("SHIM_UPSTREAM_BASE_URL must include scheme and host")
	}

	timeout := defaultTerminalEOFTimeout
	if raw := strings.TrimSpace(os.Getenv("SHIM_TERMINAL_EOF_TIMEOUT_MS")); raw != "" {
		ms, err := strconv.Atoi(raw)
		if err != nil || ms < 0 {
			return config{}, fmt.Errorf("SHIM_TERMINAL_EOF_TIMEOUT_MS must be a non-negative integer")
		}
		timeout = time.Duration(ms) * time.Millisecond
	}

	maxHeld := defaultHeldTrailerMaxBytes
	if raw := strings.TrimSpace(os.Getenv("SHIM_HELD_TRAILER_MAX_BYTES")); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n <= 0 {
			return config{}, fmt.Errorf("SHIM_HELD_TRAILER_MAX_BYTES must be a positive integer")
		}
		maxHeld = n
	}

	return config{
		ListenAddr:          listenAddr,
		UpstreamBaseURL:     upstreamURL,
		TerminalEOFTimeout:  timeout,
		HeldTrailerMaxBytes: maxHeld,
	}, nil
}

func (s *proxyServer) serveHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/health" || r.URL.Path == "/healthz" {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
		return
	}

	upstreamURL := joinUpstreamURL(s.cfg.UpstreamBaseURL, r.URL)
	req, err := http.NewRequestWithContext(r.Context(), r.Method, upstreamURL, r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	copyRequestHeaders(req.Header, r.Header)
	addForwardedHeaders(req, r)

	started := time.Now()
	resp, err := s.client.Do(req)
	if err != nil {
		if errors.Is(err, context.Canceled) || r.Context().Err() != nil {
			log.Printf("client canceled before upstream response method=%s path=%s", r.Method, r.URL.Path)
			return
		}
		log.Printf("upstream request failed method=%s path=%s upstream=%s error=%v", r.Method, r.URL.Path, upstreamURL, err)
		http.Error(w, "upstream request failed", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header)
	removeHopByHopHeaders(w.Header())
	w.WriteHeader(resp.StatusCode)

	shouldShape := shouldShapeResponse(r, resp)
	if !shouldShape {
		n, copyErr := copyAndFlush(w, resp.Body)
		logRequest(r, resp.StatusCode, started, "passthrough", n, copyErr)
		return
	}

	result := s.shapeResponsesSSE(w, resp.Body, r.Context())
	logRequest(r, resp.StatusCode, started, result.Mode, result.BytesWritten, result.Err)
}

func joinUpstreamURL(base *url.URL, incoming *url.URL) string {
	out := *base
	basePath := strings.TrimRight(out.Path, "/")
	inPath := "/" + strings.TrimLeft(incoming.Path, "/")
	if basePath == "" || basePath == "/" {
		out.Path = inPath
	} else {
		out.Path = basePath + inPath
	}
	out.RawQuery = incoming.RawQuery
	out.Fragment = ""
	return out.String()
}

func shouldShapeResponse(r *http.Request, resp *http.Response) bool {
	if r.Method == http.MethodHead {
		return false
	}
	if r.URL.Path != "/v1/responses" {
		return false
	}
	if !strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
		return false
	}
	if strings.TrimSpace(resp.Header.Get("Content-Encoding")) != "" {
		return false
	}
	return true
}

type shapeResult struct {
	Mode         string
	BytesWritten int64
	Err          error
}

func (s *proxyServer) shapeResponsesSSE(w http.ResponseWriter, body io.ReadCloser, ctx context.Context) shapeResult {
	reader := bufio.NewReader(body)
	flusher, _ := w.(http.Flusher)

	var bytesWritten int64
	var held []byte
	var trailer bytes.Buffer
	var terminalTimer *time.Timer
	var terminalTimedOut uint32
	mode := "sse_passthrough"

	flush := func() {
		if flusher != nil {
			flusher.Flush()
		}
	}
	writeBlock := func(block []byte) error {
		if len(block) == 0 {
			return nil
		}
		n, err := w.Write(block)
		bytesWritten += int64(n)
		if err == nil {
			flush()
		}
		return err
	}
	startTerminalTimer := func() {
		if s.cfg.TerminalEOFTimeout <= 0 || terminalTimer != nil {
			return
		}
		terminalTimer = time.AfterFunc(s.cfg.TerminalEOFTimeout, func() {
			atomic.StoreUint32(&terminalTimedOut, 1)
			_ = body.Close()
		})
	}
	stopTerminalTimer := func() {
		if terminalTimer != nil {
			terminalTimer.Stop()
		}
	}
	timedOut := func() bool {
		return atomic.LoadUint32(&terminalTimedOut) != 0
	}
	defer stopTerminalTimer()

	processBlock := func(block []byte) error {
		if len(block) == 0 {
			return nil
		}

		kind := classifySSEBlock(block)
		switch kind {
		case sseSuccessfulTerminal:
			if held == nil {
				held = append([]byte(nil), block...)
				mode = "terminal_held"
				startTerminalTimer()
				return nil
			}
			if trailer.Len()+len(block) > s.cfg.HeldTrailerMaxBytes {
				return fmt.Errorf("held SSE trailer exceeds %d bytes", s.cfg.HeldTrailerMaxBytes)
			}
			_, _ = trailer.Write(block)
			return nil
		case sseFailureTerminal:
			if held != nil {
				if err := writeBlock(held); err != nil {
					return err
				}
				held = nil
			}
			if trailer.Len() > 0 {
				if err := writeBlock(trailer.Bytes()); err != nil {
					return err
				}
				trailer.Reset()
			}
			return writeBlock(block)
		default:
			if held != nil {
				if trailer.Len()+len(block) > s.cfg.HeldTrailerMaxBytes {
					return fmt.Errorf("held SSE trailer exceeds %d bytes", s.cfg.HeldTrailerMaxBytes)
				}
				_, _ = trailer.Write(block)
				return nil
			}
			return writeBlock(block)
		}
	}

	var block bytes.Buffer
	for {
		if ctx.Err() != nil {
			return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: ctx.Err()}
		}

		line, err := reader.ReadBytes('\n')
		if len(line) > 0 {
			block.Write(line)
			if isBlankSSELine(line) {
				if processErr := processBlock(block.Bytes()); processErr != nil {
					return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: processErr}
				}
				block.Reset()
			}
		}

		if err != nil {
			if errors.Is(err, io.EOF) || timedOut() {
				if block.Len() > 0 {
					if processErr := processBlock(block.Bytes()); processErr != nil {
						return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: processErr}
					}
					block.Reset()
				}
				if held != nil {
					if writeErr := writeBlock(held); writeErr != nil {
						return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: writeErr}
					}
					if trailer.Len() > 0 {
						if writeErr := writeBlock(trailer.Bytes()); writeErr != nil {
							return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: writeErr}
						}
					}
				}
				if timedOut() {
					return shapeResult{Mode: "terminal_held_timeout_flush", BytesWritten: bytesWritten, Err: nil}
				}
				return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: nil}
			}
			if held != nil {
				if writeErr := writeBlock(held); writeErr != nil {
					return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: writeErr}
				}
			}
			return shapeResult{Mode: mode, BytesWritten: bytesWritten, Err: err}
		}
	}
}

type sseBlockKind int

const (
	sseNonTerminal sseBlockKind = iota
	sseSuccessfulTerminal
	sseFailureTerminal
)

func classifySSEBlock(block []byte) sseBlockKind {
	eventType := ""
	dataValues := make([]string, 0, 2)

	for _, rawLine := range bytes.Split(block, []byte{'\n'}) {
		line := bytes.TrimRight(rawLine, "\r")
		if len(line) == 0 || line[0] == ':' {
			continue
		}
		if bytes.HasPrefix(line, []byte("event:")) {
			eventType = strings.TrimSpace(string(line[len("event:"):]))
			continue
		}
		if bytes.HasPrefix(line, []byte("data:")) {
			dataValues = append(dataValues, strings.TrimSpace(string(line[len("data:"):])))
		}
	}

	if kind := classifyEventType(eventType); kind != sseNonTerminal {
		return kind
	}
	for _, data := range dataValues {
		if data == "" || data == "[DONE]" {
			continue
		}
		var payload struct {
			Type     string `json:"type"`
			Response struct {
				Status string `json:"status"`
			} `json:"response"`
		}
		if err := json.Unmarshal([]byte(data), &payload); err != nil {
			continue
		}
		if kind := classifyEventType(payload.Type); kind != sseNonTerminal {
			return kind
		}
		if kind := classifyResponseStatus(payload.Response.Status); kind != sseNonTerminal {
			return kind
		}
	}

	return sseNonTerminal
}

func classifyEventType(eventType string) sseBlockKind {
	switch strings.TrimSpace(eventType) {
	case "response.completed", "response.done":
		return sseSuccessfulTerminal
	case "response.failed", "response.incomplete", "response.cancelled", "response.canceled":
		return sseFailureTerminal
	default:
		return sseNonTerminal
	}
}

func classifyResponseStatus(status string) sseBlockKind {
	switch strings.TrimSpace(status) {
	case "completed":
		return sseSuccessfulTerminal
	case "failed", "incomplete", "cancelled", "canceled":
		return sseFailureTerminal
	default:
		return sseNonTerminal
	}
}

func isBlankSSELine(line []byte) bool {
	return len(bytes.TrimSpace(line)) == 0
}

func copyAndFlush(w http.ResponseWriter, src io.Reader) (int64, error) {
	buf := make([]byte, 32*1024)
	flusher, _ := w.(http.Flusher)
	var written int64
	for {
		nr, er := src.Read(buf)
		if nr > 0 {
			nw, ew := w.Write(buf[:nr])
			written += int64(nw)
			if ew != nil {
				return written, ew
			}
			if nr != nw {
				return written, io.ErrShortWrite
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if er != nil {
			if er == io.EOF {
				return written, nil
			}
			return written, er
		}
	}
}

func copyRequestHeaders(dst http.Header, src http.Header) {
	for k, values := range src {
		if isHopByHopHeader(k) {
			continue
		}
		for _, v := range values {
			dst.Add(k, v)
		}
	}
}

func copyResponseHeaders(dst http.Header, src http.Header) {
	for k, values := range src {
		if isHopByHopHeader(k) {
			continue
		}
		for _, v := range values {
			dst.Add(k, v)
		}
	}
	dst.Del("Content-Length")
}

func removeHopByHopHeaders(h http.Header) {
	for _, key := range hopByHopHeaders {
		h.Del(key)
	}
}

var hopByHopHeaders = []string{
	"Connection",
	"Keep-Alive",
	"Proxy-Authenticate",
	"Proxy-Authorization",
	"TE",
	"Trailer",
	"Transfer-Encoding",
	"Upgrade",
}

func isHopByHopHeader(key string) bool {
	for _, h := range hopByHopHeaders {
		if strings.EqualFold(key, h) {
			return true
		}
	}
	return false
}

func addForwardedHeaders(req *http.Request, original *http.Request) {
	host := original.Host
	if host != "" {
		req.Header.Set("X-Forwarded-Host", host)
	}
	if original.TLS != nil {
		req.Header.Set("X-Forwarded-Proto", "https")
	} else {
		req.Header.Set("X-Forwarded-Proto", "http")
	}
	if ip, _, err := net.SplitHostPort(original.RemoteAddr); err == nil && ip != "" {
		prior := req.Header.Get("X-Forwarded-For")
		if prior != "" {
			req.Header.Set("X-Forwarded-For", prior+", "+ip)
		} else {
			req.Header.Set("X-Forwarded-For", ip)
		}
	}
}

func logRequest(r *http.Request, status int, started time.Time, mode string, bytesWritten int64, err error) {
	msg := fmt.Sprintf("method=%s path=%s status=%d mode=%s bytes=%d duration_ms=%d", r.Method, r.URL.Path, status, mode, bytesWritten, time.Since(started).Milliseconds())
	if err != nil {
		log.Printf("%s error=%v", msg, err)
		return
	}
	log.Print(msg)
}

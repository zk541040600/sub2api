package main

import (
	"bufio"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestClassifySSEBlock(t *testing.T) {
	tests := []struct {
		name string
		body string
		want sseBlockKind
	}{
		{
			name: "event completed",
			body: "event: response.completed\ndata: {}\n\n",
			want: sseSuccessfulTerminal,
		},
		{
			name: "data type completed",
			body: `data: {"type":"response.completed","response":{"status":"completed"}}` + "\n\n",
			want: sseSuccessfulTerminal,
		},
		{
			name: "failed",
			body: `data: {"type":"response.failed","error":{"message":"nope"}}` + "\n\n",
			want: sseFailureTerminal,
		},
		{
			name: "delta",
			body: `data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n",
			want: sseNonTerminal,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := classifySSEBlock([]byte(tt.body)); got != tt.want {
				t.Fatalf("classifySSEBlock()=%v want %v", got, tt.want)
			}
		})
	}
}

func TestResponsesTerminalHeldUntilUpstreamEOF(t *testing.T) {
	releaseEOF := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			t.Fatalf("unexpected upstream path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		fmt.Fprint(w, `data: {"type":"response.output_text.delta","delta":"hello"}`+"\n\n")
		flusher.Flush()
		fmt.Fprint(w, `data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n")
		flusher.Flush()
		<-releaseEOF
	}))
	defer upstream.Close()

	upstreamURL, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatal(err)
	}
	shim := httptest.NewServer(&proxyServer{
		cfg: config{
			UpstreamBaseURL:     upstreamURL,
			TerminalEOFTimeout:  2 * time.Second,
			HeldTrailerMaxBytes: defaultHeldTrailerMaxBytes,
		},
		client: upstream.Client(),
	})
	defer shim.Close()

	resp, err := shim.Client().Post(shim.URL+"/v1/responses", "application/json", strings.NewReader(`{"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	reader := bufio.NewReader(resp.Body)
	first, err := readUntilBlankLine(reader)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(first, "response.output_text.delta") {
		t.Fatalf("first event = %q", first)
	}

	nextCh := make(chan string, 1)
	errCh := make(chan error, 1)
	go func() {
		next, err := readUntilBlankLine(reader)
		if err != nil {
			errCh <- err
			return
		}
		nextCh <- next
	}()

	select {
	case got := <-nextCh:
		t.Fatalf("terminal flushed before upstream EOF: %q", got)
	case err := <-errCh:
		t.Fatalf("read failed before upstream EOF: %v", err)
	case <-time.After(100 * time.Millisecond):
	}

	close(releaseEOF)

	select {
	case got := <-nextCh:
		if !strings.Contains(got, "response.completed") {
			t.Fatalf("final event = %q", got)
		}
	case err := <-errCh:
		t.Fatalf("read failed after upstream EOF: %v", err)
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for held terminal event")
	}
}

func TestFailureTerminalIsNotHeld(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		fmt.Fprint(w, `data: {"type":"response.failed","error":{"message":"bad"}}`+"\n\n")
		flusher.Flush()
		time.Sleep(200 * time.Millisecond)
	}))
	defer upstream.Close()

	upstreamURL, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatal(err)
	}
	shim := httptest.NewServer(&proxyServer{
		cfg: config{
			UpstreamBaseURL:     upstreamURL,
			TerminalEOFTimeout:  2 * time.Second,
			HeldTrailerMaxBytes: defaultHeldTrailerMaxBytes,
		},
		client: upstream.Client(),
	})
	defer shim.Close()

	resp, err := shim.Client().Post(shim.URL+"/v1/responses", "application/json", strings.NewReader(`{"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	ch := make(chan string, 1)
	go func() {
		got, _ := readUntilBlankLine(bufio.NewReader(resp.Body))
		ch <- got
	}()

	select {
	case got := <-ch:
		if !strings.Contains(got, "response.failed") {
			t.Fatalf("got %q", got)
		}
	case <-time.After(100 * time.Millisecond):
		t.Fatal("failure terminal was held unexpectedly")
	}
}

func readUntilBlankLine(r *bufio.Reader) (string, error) {
	var b strings.Builder
	for {
		line, err := r.ReadString('\n')
		if line != "" {
			b.WriteString(line)
		}
		if strings.TrimSpace(line) == "" && b.Len() > 0 {
			return b.String(), nil
		}
		if err != nil {
			return b.String(), err
		}
	}
}

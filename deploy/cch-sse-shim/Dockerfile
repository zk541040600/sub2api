FROM golang:1.22-alpine AS builder

WORKDIR /src
COPY go.mod ./
COPY main.go ./
RUN go build -trimpath -ldflags="-s -w" -o /out/cch-sse-shim .

FROM alpine:3.20

RUN apk add --no-cache ca-certificates
COPY --from=builder /out/cch-sse-shim /usr/local/bin/cch-sse-shim

EXPOSE 18081
ENTRYPOINT ["/usr/local/bin/cch-sse-shim"]


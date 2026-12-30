import Foundation
import Network

/// A low-latency JSON-over-HTTP/1.1 Keep-Alive server on 127.0.0.1 for the brain.
/// Every request must carry the session token in X-Glide-Token. Persistent
/// connections eliminate per-call TCP handshake overhead during rapid action loops
/// while enforcing strict framing, header/body limits, and idle connection timeouts.
final class Server {
    typealias Handler = (String, [String: Any]) async -> [String: Any]
    static let maxHeaderBytes = 64 * 1024
    static let maxBodyBytes = 16 * 1024 * 1024
    static let idleTimeoutSeconds: TimeInterval = 60

    let listener: NWListener
    let token: String
    let handler: Handler
    let queue = DispatchQueue(label: "glide.http")

    init(port: UInt16, token: String, handler: @escaping Handler) throws {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!)
        params.allowLocalEndpointReuse = true
        if let tcp = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            tcp.noDelay = true
        }
        listener = try NWListener(using: params)
        self.token = token
        self.handler = handler
        listener.newConnectionHandler = { [weak self] c in self?.accept(c) }
        listener.start(queue: queue)
    }

    func accept(_ c: NWConnection) {
        c.start(queue: queue)
        read(c, buffer: Data())
    }

    func read(_ c: NWConnection, buffer: Data) {
        switch Self.parse(buffer) {
        case .complete(let req, let consumed):
            let leftover = Data(buffer.dropFirst(consumed))
            self.handle(c, req, leftover: leftover)
            return
        case .invalid(let status, let msg):
            self.send(c, status, ["error": msg], close: true, leftover: Data())
            return
        case .incomplete:
            break
        }

        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + Self.idleTimeoutSeconds)
        timer.setEventHandler { [weak c] in c?.cancel() }
        timer.resume()

        c.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, done, err in
            timer.cancel()
            guard let self else { return }
            var buf = buffer
            if let data { buf.append(data) }
            switch Self.parse(buf) {
            case .complete(let req, let consumed):
                let leftover = Data(buf.dropFirst(consumed))
                self.handle(c, req, leftover: leftover)
            case .invalid(let status, let msg):
                self.send(c, status, ["error": msg], close: true, leftover: Data())
            case .incomplete:
                if done || err != nil {
                    c.cancel()
                } else {
                    self.read(c, buffer: buf)
                }
            }
        }
    }

    struct Req {
        let path: String
        let version: String
        let headers: [String: String]
        let body: Data
        let wantsClose: Bool
    }

    enum ParseResult {
        case incomplete
        case invalid(Int, String)
        case complete(Req, Int)
    }

    static func parse(_ buf: Data) -> ParseResult {
        let sep = Data("\r\n\r\n".utf8)
        guard let r = buf.range(of: sep) else {
            if buf.count > maxHeaderBytes { return .invalid(431, "headers too large") }
            return .incomplete
        }
        if r.lowerBound > maxHeaderBytes {
            return .invalid(431, "headers too large")
        }
        guard let head = String(data: buf[..<r.lowerBound], encoding: .utf8) else {
            return .invalid(400, "invalid header encoding")
        }
        var lines = head.components(separatedBy: "\r\n")
        guard !lines.isEmpty else { return .invalid(400, "empty request") }
        let first = lines.removeFirst().split(separator: " ", omittingEmptySubsequences: false)
        guard first.count == 3, !first[0].isEmpty, !first[1].isEmpty,
              first[2] == "HTTP/1.1" || first[2] == "HTTP/1.0" else {
            return .invalid(400, "malformed request line")
        }
        let version = String(first[2])
        let path = String(first[1])

        var headers: [String: String] = [:]
        var contentLength: Int? = nil
        var connTokens = Set<String>()
        for l in lines {
            guard let i = l.firstIndex(of: ":") else { return .invalid(400, "malformed header") }
            let name = l[..<i].trimmingCharacters(in: .whitespaces).lowercased()
            let val = l[l.index(after: i)...].trimmingCharacters(in: .whitespaces)
            if name == "transfer-encoding" {
                return .invalid(400, "transfer-encoding unsupported")
            }
            if name == "content-length" {
                guard let parsed = Int(val), parsed >= 0 else { return .invalid(400, "invalid content-length") }
                if let prev = contentLength, prev != parsed { return .invalid(400, "conflicting content-length") }
                contentLength = parsed
            }
            if name == "connection" {
                for tok in val.lowercased().split(separator: ",") {
                    let clean = tok.trimmingCharacters(in: .whitespaces)
                    if !clean.isEmpty { connTokens.insert(clean) }
                }
            }
            headers[name] = val
        }
        let len = contentLength ?? 0
        if len > maxBodyBytes {
            return .invalid(413, "body too large")
        }
        let bodyStart = r.upperBound
        guard buf.count - bodyStart >= len else { return .incomplete }
        let bodyEnd = bodyStart + len
        let wantsClose = (version == "HTTP/1.0")
            ? !connTokens.contains("keep-alive")
            : connTokens.contains("close")
        let req = Req(
            path: path,
            version: version,
            headers: headers,
            body: Data(buf[bodyStart..<bodyEnd]),
            wantsClose: wantsClose
        )
        return .complete(req, bodyEnd)
    }

    func handle(_ c: NWConnection, _ req: Req, leftover: Data) {
        guard req.headers["x-glide-token"] == token else {
            return send(c, 401, ["error": "bad token"], close: true, leftover: Data())
        }
        let json: [String: Any]
        if req.body.isEmpty {
            json = [:]
        } else {
            guard let obj = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any] else {
                return send(c, 400, ["error": "invalid json body"], close: req.wantsClose, leftover: leftover)
            }
            json = obj
        }
        Task {
            let out = await self.handler(req.path, json)
            self.send(c, out["error"] != nil && out["ok"] == nil ? 400 : 200, out, close: req.wantsClose, leftover: leftover)
        }
    }

    func send(_ c: NWConnection, _ status: Int, _ obj: [String: Any], close: Bool, leftover: Data) {
        let body = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data("{}".utf8)
        let conn = close ? "close" : "keep-alive"
        let reason: String
        switch status {
        case 200: reason = "OK"
        case 401: reason = "Unauthorized"
        case 413: reason = "Payload Too Large"
        case 431: reason = "Request Header Fields Too Large"
        default: reason = "Bad Request"
        }
        let head = "HTTP/1.1 \(status) \(reason)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: \(conn)\r\n\r\n"
        var d = Data(head.utf8)
        d.append(body)
        c.send(content: d, completion: .contentProcessed { [weak self] err in
            if close || err != nil {
                c.cancel()
            } else {
                self?.queue.async { self?.read(c, buffer: leftover) }
            }
        })
    }
}

import Foundation
import Network

/// A tiny JSON-over-HTTP server on 127.0.0.1 for the brain. Every request
/// must carry the session token in X-Glide-Token.
final class Server {
    typealias Handler = (String, [String: Any]) async -> [String: Any]
    let listener: NWListener
    let token: String
    let handler: Handler
    let queue = DispatchQueue(label: "glide.http")

    init(port: UInt16, token: String, handler: @escaping Handler) throws {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!)
        params.allowLocalEndpointReuse = true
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
        c.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, done, err in
            guard let self else { return }
            var buf = buffer
            if let data { buf.append(data) }
            if let req = Self.parse(buf) {
                self.handle(c, req)
            } else if done || err != nil {
                c.cancel()
            } else {
                self.read(c, buffer: buf)
            }
        }
    }

    struct Req { let path: String; let headers: [String: String]; let body: Data }

    static func parse(_ buf: Data) -> Req? {
        guard let r = buf.range(of: Data("\r\n\r\n".utf8)) else { return nil }
        guard let head = String(data: buf[..<r.lowerBound], encoding: .utf8) else { return nil }
        var lines = head.components(separatedBy: "\r\n")
        let first = lines.removeFirst().split(separator: " ")
        var headers: [String: String] = [:]
        for l in lines {
            if let i = l.firstIndex(of: ":") {
                headers[l[..<i].lowercased()] = l[l.index(after: i)...].trimmingCharacters(in: .whitespaces)
            }
        }
        let len = max(0, Int(headers["content-length"] ?? "0") ?? 0)
        let body = buf[r.upperBound...]
        guard body.count >= len else { return nil }
        return Req(path: first.count > 1 ? String(first[1]) : "/", headers: headers, body: Data(body.prefix(len)))
    }

    func handle(_ c: NWConnection, _ req: Req) {
        guard req.headers["x-glide-token"] == token else {
            return send(c, 401, ["error": "bad token"])
        }
        let json = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any] ?? [:]
        Task {
            let out = await self.handler(req.path, json)
            self.send(c, out["error"] != nil && out["ok"] == nil ? 400 : 200, out)
        }
    }

    func send(_ c: NWConnection, _ status: Int, _ obj: [String: Any]) {
        let body = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data("{}".utf8)
        let head = "HTTP/1.1 \(status) \(status == 200 ? "OK" : "Error")\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var d = Data(head.utf8)
        d.append(body)
        c.send(content: d, completion: .contentProcessed { _ in c.cancel() })
    }
}

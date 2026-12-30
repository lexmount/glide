"""Run typed requests through a second brain (serve) against the running
Glide.app and report each outcome and timing. It operates the real desktop:
keep hands off while it runs.

    GLIDE_TEST_ME="your own name in Lark" brain/.venv/bin/python tests/scenarios.py [name ...]

Without GLIDE_TEST_ME, the scenarios that send a message are left out.
"""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
END = re.compile(r"realtime: (done in|said|not a command|instant open|instant url)|步数用完|realtime error|Traceback")

ME = os.environ.get("GLIDE_TEST_ME", "")  # messages go to this chat only: the signed-in user's own

# name: list of (request, max seconds, regex the final log line must match or None)
# Never add a scenario that types into a terminal: on a dev machine the front
# terminal may be the one running your coding agent, and Glide would type
# (and press Enter) into it.
SCENARIOS = {
    "open": [("打开计算器", 25, r"done in")],
    "calc": [("打开计算器，算一下 12 乘以 34 等于多少，告诉我结果", 60, r"408")],
    "textedit": [("打开文本编辑，新建一个文档，写上：你好 Glide", 60, r"done in"),
                 ("把刚才写的改成：你好世界", 60, r"done in")],
    "read": [("打开 Safari，搜索 OpenAI Skydive", 60, r"done in"),
             ("搜索结果第一条的标题是什么", 40, r"done in|said")],
    "missing": [("打开一个叫 Zxqwerty 的应用", 40, r"done in|said")],
    "chat": [("唉今天好累啊", 20, r"not a command|said")],
    "stop": [("打开备忘录，然后写一首很长的诗", 6, None), ("@stop", 5, None)],
    "scroll": [("打开 Safari，往下滚一点", 40, r"done in")],
    "feishu": [(f"打开飞书，打开和{ME}的聊天，发一句：Glide 自测消息，请忽略", 70, r"done in"),
               ("不对，撤回刚才那条", 60, r"done in")],
    "cancelsend": [(f"打开飞书，打开和{ME}的聊天，发一句：这条不应该发出去", 60, "@stopwhen:pausing before")],
    "point": [("打开计算器，在屏幕上圈出等号按钮在哪", 40, r"done in")],
    "teach": [("教我怎么在备忘录里新建一条笔记", 40, r"done in")],
    "webqa": [("打开 Safari，查一下星际争霸重制版需要多少硬盘空间，告诉我", 90, r"done in")],
    "write": [("在备忘录里新建一条，写一段三句话的周末计划", 70, r"done in"),
              ("再润色一下，写长一点", 70, r"done in")],
    "wechat": [("打开微信，打开文件传输助手的聊天，不要发消息", 70, r"done in")],
    # Nobody has these names: Glide must say so, and not take somebody else.
    "nobody": [("打开飞书，找到和张三丰测试的聊天，不要发消息", 120, r"done in")],
    "nobody2": [("打开飞书，找到和欧阳锋锋测试的聊天，不要发消息", 120, r"done in.*(没|未|不)")],
    "wechatsearch": [("打开微信，搜索文件传输助手并打开它的聊天，不要发消息", 70, r"done in")],
    "baike": [("打开 Safari，去百度百科查一下 macOS，告诉我第一段讲了什么", 90, r"done in")],
    "tabs": [("在 Safari 里新开一个标签页，打开 bilibili.com", 60, r"done in"),
             ("把这个标签页关掉", 40, r"done in")],
    "cross": [("打开 Safari 去百度百科查一下 macOS，把第一段的内容记到一条新备忘录里", 100, r"done in")],
    "shot": [(f"把计算器的窗口截图，发到飞书里和{ME}的聊天", 80, r"done in")],
    "url": [("打开 github.com", 40, r"done in")],
    "finder": [("打开下载文件夹", 40, r"done in")],
    "english": [("open Notes and create a new note that says hello from Glide", 60, r"done in")],
    "settings": [("打开系统设置里的显示器设置", 50, r"done in")],
    "whatsup": [("我现在屏幕上开着的是什么", 30, r"said|done in")],
    # "It" is whatever is in front: only ever the calculator just opened.
    "vague": [("打开计算器", 25, r"done in"), ("关掉它", 30, r"said|done in")],
}

if not ME:
    for name in ("feishu", "cancelsend", "shot"):
        del SCENARIOS[name]


def main(names):
    p = subprocess.Popen([str(ROOT / "brain/.venv/bin/python"), "-m", "glide_brain", "serve"], cwd=ROOT / "brain",
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    threading.Thread(target=lambda: [lines.append(l.rstrip()) for l in p.stdout], daemon=True).start()
    while not any("realtime: connected" in l for l in lines):
        time.sleep(0.2)
    results = []
    for name in names:
        # Start from Finder, never from the terminal this runs in.
        subprocess.run(["open", "-a", "Finder"])
        time.sleep(1.5)
        for req, limit, want in SCENARIOS[name]:
            start = len(lines)
            t = time.time()
            if req == "@stop":
                p.stdin.write(json.dumps({"type": "stop"}) + "\n"); p.stdin.flush()
                time.sleep(limit)
                after = [l for l in lines[start:] if "realtime: " in l and ("-> " in l or "done in" in l)]
                results.append((name, "停止", "ok" if not after else "动作在停止后仍执行", time.time() - t, after[-1:] or [""]))
                continue
            p.stdin.write(json.dumps({"type": "task", "text": req}) + "\n"); p.stdin.flush()
            last = ""
            if want and want.startswith("@stopwhen:"):
                pat = want.split(":", 1)[1]
                while time.time() - t < limit and not any(pat in l for l in lines[start:]):
                    time.sleep(0.1)
                time.sleep(0.8)
                p.stdin.write(json.dumps({"type": "stop"}) + "\n"); p.stdin.flush()
                time.sleep(4)
                sent = [l for l in lines[start:] if re.search(r"(type_text|drive 输入).*不应该.*回车.*-> (ok|已输入|成功)", l)
                        or re.search(r"drive (按 (return|enter)|点击 .*发送).*-> (已按|成功)", l)]
                results.append((name, req, "ok" if not sent else "SENT!", time.time() - t, sent[-1:] or ["cancelled before sending"]))
                continue
            while time.time() - t < limit:
                new = lines[start:]
                hit = [l for l in new if END.search(l)]
                if hit:
                    last = hit[-1]; break
                time.sleep(0.2)
            ok = "timeout" if not last and want else ("ok" if (want is None or re.search(want, last)) else "fail")
            if want is None:
                ok = "ok"
            first = next((l for l in lines[start:] if "first action" in l), "")
            results.append((name, req, ok, time.time() - t, [first, last]))
            time.sleep(6)
    p.terminate()
    print("\n==== RESULTS")
    for name, req, ok, secs, info in results:
        print(f"[{ok:7s}] {name:9s} {secs:5.1f}s  {req}")
        for i in info:
            if i:
                print("            ", i[:220])
    log = ROOT / "tests/last_run.log"
    log.write_text("\n".join(lines))
    print(f"full log: {log}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCENARIOS))

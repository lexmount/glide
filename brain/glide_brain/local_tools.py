"""Safe local file, Office document, and secret-isolated shell tools (Onsight-CUA plane).

All operations run strictly without regular expressions and strip host API keys/tokens
before spawning any subprocess, mirroring Onsight CUA's `buildSafeBashEnv` isolation.
"""

from __future__ import annotations

import asyncio
import collections
import os
import shlex
import signal
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

SAFE_HOST_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "COLORTERM",
    "TZ",
    "TMPDIR",
    "DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "XDG_SESSION_TYPE",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "DBUS_SESSION_BUS_ADDRESS",
    "WAYLAND_DISPLAY",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "NO_PROXY",
    "no_proxy",
)

_DESTRUCTIVE_BINS = frozenset({
    "sudo",
    "su",
    "rm",
    "rmdir",
    "mkfs",
    "dd",
    "fdisk",
    "diskutil",
    "shutdown",
    "reboot",
    "halt",
    "killall",
    "pkill",
    "launchctl",
    "dscl",
    "networksetup",
    "csrutil",
    "spctl",
})

_DANGEROUS_GIT_SUBS = frozenset({"push", "reset", "clean", "rebase", "force-push"})
_DANGEROUS_PIP_SUBS = frozenset({"uninstall"})


def sanitize_path(raw_path: str | None) -> str:
    """Remove bundled/agent virtualenvs from PATH so shell commands hit system tools."""
    venv = os.environ.get("VIRTUAL_ENV", "").rstrip("/")
    venv_bin = f"{venv}/bin" if venv else ""
    parts: list[str] = []
    for item in (raw_path or "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin").split(":"):
        clean = item.strip().rstrip("/")
        if not clean:
            continue
        if venv_bin and clean == venv_bin:
            continue
        if clean.endswith("/.venv/bin") or clean.endswith("/.venv"):
            continue
        if "/Glide.app/Contents/Resources/brain" in clean:
            continue
        if clean not in parts:
            parts.append(clean)
    for sys_dir in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"):
        if sys_dir not in parts and Path(sys_dir).is_dir():
            parts.append(sys_dir)
    return ":".join(parts)


def build_safe_shell_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return an allowlisted desktop shell environment with ALL API keys and tokens stripped."""
    env: dict[str, str] = {
        "PATH": sanitize_path(os.environ.get("PATH")),
        "LANG": os.environ.get("LANG") or "en_US.UTF-8",
        "HOME": os.environ.get("HOME") or str(Path.home()),
        "TMPDIR": os.environ.get("TMPDIR") or "/tmp",
    }
    for key in SAFE_HOST_ENV_KEYS:
        if key == "PATH":
            continue
        val = os.environ.get(key)
        if val:
            env[key] = val
    if extra:
        for k, v in extra.items():
            if isinstance(k, str) and isinstance(v, str):
                env[k] = v
    return env


def _split_shell_segments(command: str) -> list[list[str]]:
    """Split a shell line into unquoted command segments using shlex (zero regex)."""
    segments: list[list[str]] = []
    cur: list[str] = []
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
    for tok in tokens:
        if tok in (";", "&&", "||", "|", "&", "(", ")"):
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)
    return segments


def classify_shell_safety(command: str) -> tuple[bool, str]:
    """Classify whether a shell command requires user confirmation (irreversible/destructive)."""
    raw = (command or "").strip()
    if not raw:
        return False, ""
    low = raw.lower()
    if "/etc/sudoers" in low or "chmod -r 777" in low or "chmod 777 /" in low:
        return True, "modifies sensitive system permissions"
    for seg in _split_shell_segments(raw):
        idx = 0
        while idx < len(seg) and "=" in seg[idx] and not seg[idx].startswith("-"):
            idx += 1
        if idx >= len(seg):
            continue
        head = seg[idx].rsplit("/", 1)[-1].lower()
        rest = [t.lower() for t in seg[idx + 1 :]]
        if head in _DESTRUCTIVE_BINS:
            # Allow strictly read-only diskutil/launchctl info subcommands
            if head == "diskutil" and rest and rest[0] in ("list", "info"):
                continue
            if head == "launchctl" and rest and rest[0] in ("list", "print"):
                continue
            return True, f"runs potentially destructive command '{head}'"
        if head == "git" and rest and rest[0] in _DANGEROUS_GIT_SUBS:
            return True, f"runs 'git {rest[0]}'"
        if head in ("pip", "pip3", "uv") and any(t in _DANGEROUS_PIP_SUBS for t in rest):
            return True, f"uninstalls packages via '{head}'"
        if head in ("curl", "wget") and any(t in ("-x", "--request", "-d", "--data", "--data-binary", "-f", "--form", "-t", "--upload-file") for t in rest):
            return True, f"sends outbound network mutation via '{head}'"
    return False, ""


async def run_safe_shell(cmd: str, *, timeout_s: float = 15.0, cwd: str = "") -> dict[str, Any]:
    """Execute one shell command in a secret-isolated desktop environment with hard timeout."""
    command = (cmd or "").strip()
    if not command:
        return {"ok": False, "exit_code": -1, "output": "empty command"}
    if cwd is not None and cwd != "":
        p_cwd = Path(cwd).expanduser()
        if not p_cwd.is_dir():
            return {"ok": False, "exit_code": -1, "output": f"working directory does not exist: {cwd!r}"}
        work_dir = str(p_cwd)
    else:
        work_dir = str(Path.home())
    timeout = max(1.0, min(60.0, float(timeout_s)))
    env = build_safe_shell_env()
    proc = None
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=work_dir,
            env=env,
            start_new_session=True,
        )
        try:
            raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except Exception:
                pass
            return {"ok": False, "exit_code": -1, "output": f"command timed out after {timeout:.0f}s"}
        except asyncio.CancelledError:
            _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                pass
            raise
        text = (raw_out or b"").decode("utf-8", errors="replace").strip()
        if len(text) > 6000:
            text = text[:4500] + f"\n...[truncated {len(text) - 5500} chars]...\n" + text[-1000:]
        rc = int(proc.returncode or 0)
        return {"ok": rc == 0, "exit_code": rc, "output": text or "(no output)"}
    except asyncio.CancelledError:
        if proc is not None:
            _kill_process_group(proc)
        raise
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "exit_code": -1, "output": f"{type(exc).__name__}: {exc}"}


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Terminate the entire process group started by `run_safe_shell` even if the shell leader already exited."""
    pid = getattr(proc, "pid", None)
    if pid and hasattr(os, "killpg"):
        try:
            os.killpg(pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            pass
        except Exception:
            pass
    if proc.returncode is None:
        try:
            proc.kill()
        except Exception:
            pass


def _col_index_from_ref(cell_ref: str) -> int:
    col = 0
    for ch in cell_ref:
        if "A" <= ch <= "Z":
            col = col * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            col = col * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(0, col - 1)


_MAX_OFFICE_XML_BYTES = 25_000_000


def _read_xlsx_stdlib(path: Path, max_chars: int, sheet_filter: str = "") -> str:
    """Zero-dependency streaming .xlsx reader using stdlib zipfile + ElementTree.iterparse."""
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            info = zf.getinfo("xl/sharedStrings.xml")
            if info.file_size > _MAX_OFFICE_XML_BYTES:
                raise ValueError(f"workbook sharedStrings XML too large ({info.file_size // 1024} KB)")
            with zf.open("xl/sharedStrings.xml") as fp:
                for _ev, elem in ET.iterparse(fp, events=("end",)):
                    if elem.tag.endswith("}si") or elem.tag == "si":
                        parts = [el.text or "" for el in elem.iter() if el.tag.endswith("}t") or el.tag == "t"]
                        shared.append("".join(parts))
                        elem.clear()

        # Resolve sheet titles -> paths from workbook.xml + rels (bounded metadata XML)
        sheet_entries: list[tuple[str, str]] = []
        has_wb_xml = "xl/workbook.xml" in names
        has_rels_xml = "xl/_rels/workbook.xml.rels" in names
        if has_wb_xml or has_rels_xml:
            if not (has_wb_xml and has_rels_xml):
                raise ValueError("incomplete workbook metadata XML parts")
            if (
                zf.getinfo("xl/workbook.xml").file_size > 2_000_000
                or zf.getinfo("xl/_rels/workbook.xml.rels").file_size > 2_000_000
            ):
                raise ValueError("workbook metadata XML exceeds size guard")
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_map: dict[str, str] = {}
            for rel in rels_root:
                rid = rel.attrib.get("Id") or ""
                tgt = (rel.attrib.get("Target") or "").lstrip("/")
                if rid and tgt:
                    rid_map[rid] = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for sh in wb_root.iter():
                if sh.tag.endswith("}sheet") or sh.tag == "sheet":
                    sname = sh.attrib.get("name") or "Sheet"
                    rid = ""
                    for k, v in sh.attrib.items():
                        if k.endswith("}id") or k == "r:id":
                            rid = v
                            break
                    target = rid_map.get(rid, "")
                    if not rid or not target or target not in names:
                        raise ValueError(f"workbook sheet '{sname}' has unresolved relationship target")
                    sheet_entries.append((sname, target))
        if not sheet_entries:
            ws_files = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            sheet_entries = [(Path(w).stem, w) for w in ws_files]
        if not sheet_entries:
            raise ValueError("workbook contains no readable worksheet XML parts")

        out_lines = [f"Workbook sheets ({len(sheet_entries)}): " + ", ".join(s for s, _ in sheet_entries)]
        used = len(out_lines[0])
        want = sheet_filter.strip().lower()
        matched_sheets = 0
        target_entries = [(s, p) for s, p in sheet_entries if (not want or want in s.lower())]
        per_sheet_budget = max(1200, (max_chars - used) // max(1, len(target_entries)))
        head_cap = 22 if len(target_entries) <= 2 else 12
        tail_cap = 35 if len(target_entries) <= 2 else 16
        for sname, spath in target_entries:
            matched_sheets += 1
            header = f"\n--- Sheet: {sname} ---"
            if zf.getinfo(spath).file_size > _MAX_OFFICE_XML_BYTES:
                raise ValueError(f"worksheet '{sname}' XML exceeds streaming size guard")
            head_rows: list[str] = []
            tail_rows: collections.deque[str] = collections.deque(maxlen=tail_cap)
            total_rows = 0
            with zf.open(spath) as fp:
                for _ev, row in ET.iterparse(fp, events=("end",)):
                    if not (row.tag.endswith("}row") or row.tag == "row"):
                        continue
                    vals: dict[int, str] = {}
                    max_c = -1
                    for cell in row:
                        if not (cell.tag.endswith("}c") or cell.tag == "c"):
                            continue
                        ref = cell.attrib.get("r") or ""
                        cidx = _col_index_from_ref(ref) if ref else (max_c + 1)
                        ctype = cell.attrib.get("t") or ""
                        val = ""
                        if ctype == "inlineStr":
                            val = "".join(el.text or "" for el in cell.iter() if el.tag.endswith("}t") or el.tag == "t")
                        else:
                            v_el = next((el for el in cell if el.tag.endswith("}v") or el.tag == "v"), None)
                            raw_v = (v_el.text or "") if v_el is not None else ""
                            if ctype == "s":
                                if "xl/sharedStrings.xml" not in names or not raw_v.isdigit():
                                    raise ValueError("workbook references missing sharedStrings table")
                                si = int(raw_v)
                                if not (0 <= si < len(shared)):
                                    raise ValueError(f"workbook sharedStrings index {si} out-of-range")
                                val = shared[si]
                            elif raw_v:
                                val = raw_v
                            else:
                                f_el = next((el for el in cell if el.tag.endswith("}f") or el.tag == "f"), None)
                                if f_el is not None and (f_el.text or "").strip():
                                    val = "=" + (f_el.text or "").strip()
                        val = val.replace("\n", " ").strip()
                        if val:
                            vals[cidx] = val
                            max_c = max(max_c, cidx)
                    row.clear()
                    if max_c < 0:
                        continue
                    col_cap = 40
                    line = " | ".join(vals.get(i, "") for i in range(min(max_c + 1, col_cap)))
                    if max_c + 1 > col_cap:
                        line += f" | ...(+{max_c + 1 - col_cap} cols)"
                    if total_rows < head_cap:
                        head_rows.append(line)
                    else:
                        tail_rows.append(line)
                    total_rows += 1
                    if total_rows >= 8000:
                        break
            sheet_lines = [header]
            omitted = max(0, total_rows - len(head_rows) - len(tail_rows))
            if omitted > 0:
                sheet_lines.extend(head_rows)
                sheet_lines.append(f"... [{omitted} middle rows omitted; showing latest {len(tail_rows)} rows of {total_rows}] ...")
                sheet_lines.extend(tail_rows)
            else:
                sheet_lines.extend(head_rows)
                sheet_lines.extend(tail_rows)
            sheet_text = "\n".join(sheet_lines)
            if len(sheet_text) > per_sheet_budget and len(target_entries) > 1:
                half = max(400, per_sheet_budget // 2 - 40)
                sheet_text = sheet_text[:half] + "\n... [sheet middle trimmed] ...\n" + sheet_text[-half:]
            out_lines.append(sheet_text)
            used += len(sheet_text) + 1
            if used >= max_chars:
                break
        if want and matched_sheets == 0:
            raise ValueError(f"sheet matching {sheet_filter!r} not found in workbook")
        return "\n".join(out_lines)[:max_chars]


def _read_docx_stdlib(path: Path, max_chars: int) -> str:
    """Zero-dependency streaming .docx reader using stdlib zipfile + ElementTree.iterparse."""
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("invalid docx: missing word/document.xml")
        if zf.getinfo("word/document.xml").file_size > _MAX_OFFICE_XML_BYTES:
            raise ValueError("docx XML exceeds streaming size guard")
        paras: list[str] = []
        used = 0
        with zf.open("word/document.xml") as fp:
            for _ev, p in ET.iterparse(fp, events=("end",)):
                if not (p.tag.endswith("}p") or p.tag == "p"):
                    continue
                txt = "".join(el.text or "" for el in p.iter() if el.tag.endswith("}t") or el.tag == "t").strip()
                p.clear()
                if txt:
                    paras.append(txt)
                    used += len(txt) + 1
                    if used >= max_chars:
                        break
        return "\n".join(paras)[:max_chars]


def _read_pdf_text(path: Path, max_chars: int) -> str:
    """Best-effort local PDF text extraction (pypdf / pdftotext / strings fallback)."""
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(str(path))
        chunks: list[str] = []
        used = 0
        for i, page in enumerate(reader.pages[:30]):
            t = (page.extract_text() or "").strip()
            if t:
                chunk = f"[Page {i + 1}]\n{t}"
                chunks.append(chunk)
                used += len(chunk)
                if used >= max_chars:
                    break
        if chunks:
            return "\n\n".join(chunks)[:max_chars]
    except Exception:
        pass
    try:
        res = subprocess.run(
            ["pdftotext", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=5,
            env=build_safe_shell_env(),
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()[:max_chars]
    except Exception:
        pass
    raise RuntimeError("PDF text extraction unavailable; open with open_path or inspect visually")


def read_local_file(path: str, *, max_chars: int = 8000, sheet: str = "") -> dict[str, Any]:
    """Read a local file (text, code, CSV, JSON, .xlsx, .docx, .pdf) cleanly into bounded text."""
    raw = path if isinstance(path, str) else ""
    if not raw or not raw.strip():
        return {"ok": False, "error": "missing path"}
    p = Path(raw).expanduser()
    if not p.exists():
        return {"ok": False, "error": f"file not found: {p}"}
    if p.is_dir():
        entries = sorted(x.name + ("/" if x.is_dir() else "") for x in list(p.iterdir())[:80])
        return {"ok": True, "path": str(p), "content": "Directory listing:\n" + "\n".join(entries)}
    cap = max(500, min(20000, int(max_chars or 8000)))
    suffix = p.suffix.lower()
    size_kb = max(0, (p.stat().st_size + 512) // 1024)
    try:
        if suffix == ".xlsx":
            text = _read_xlsx_stdlib(p, cap, sheet_filter=sheet)
        elif suffix == ".docx":
            text = _read_docx_stdlib(p, cap)
        elif suffix == ".pdf":
            text = _read_pdf_text(p, cap)
        else:
            byte_limit = min(512_000, cap * 4 + 4096)
            with p.open("rb") as fp:
                raw_bytes = fp.read(byte_limit + 1)
            was_byte_truncated = len(raw_bytes) > byte_limit
            decoded = raw_bytes[:byte_limit].decode("utf-8", errors="replace")
            if len(decoded) > cap or was_byte_truncated:
                text = decoded[:cap] + f"\n...[truncated, file size {size_kb} KB]"
            else:
                text = decoded
        return {"ok": True, "path": str(p), "size_kb": size_kb, "content": text}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "path": str(p), "error": f"{type(exc).__name__}: {exc}"}


def write_local_file(path: str, content: str | None, *, append: bool = False) -> dict[str, Any]:
    """Write or append UTF-8 text to a local file cleanly (validates UTF-8 BEFORE truncating)."""
    raw = path if isinstance(path, str) else ""
    if not raw or not raw.strip():
        return {"ok": False, "error": "missing path"}
    if content is None or not isinstance(content, str):
        return {"ok": False, "error": "missing required 'content' string"}
    if not isinstance(append, bool):
        return {"ok": False, "error": "invalid 'append' field (must be boolean true or false)"}
    try:
        # Encode strictly BEFORE opening/truncating target path so lone UTF-16 surrogates
        # NEVER destroy an existing file!
        payload = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        return {"ok": False, "path": str(Path(raw).expanduser()), "error": f"UnicodeEncodeError: {exc}"}
    p = Path(raw).expanduser()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "ab" if append else "wb"
        with p.open(mode) as fp:
            fp.write(payload)
        return {"ok": True, "path": str(p), "bytes": len(payload)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "path": str(p), "error": f"{type(exc).__name__}: {exc}"}

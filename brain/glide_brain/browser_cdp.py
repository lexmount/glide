"""Lightweight Chrome DevTools Protocol (CDP) browser control plane (inspired by Onsight-CUA).

Auto-discovers any running Chromium-family DevTools endpoint (`:9222`, `:9223`, `:9229`,
or `GLIDE_CDP_URL`) for exact DOM snapshots, tab-bound ref clicking/filling, and JS evaluation.
Strictly zero regexes and zero hardcoded app-specific AppleScript fallbacks.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit, urlunsplit

import httpx
import websockets

from .semantic_gate import _strict_bool
from .text_utils import has_url_scheme


def _norm_url(url: str) -> str:
    """Normalize a URL by lowercasing ONLY scheme and authority host while preserving exact path/query/fragment."""
    raw = (url or "").strip()
    if not raw:
        return ""
    if has_url_scheme(raw):
        colon = raw.find(":")
        if raw[colon : colon + 3] == "://":
            rest = raw[colon + 3 :]
            cut = len(rest)
            for idx, ch in enumerate(rest):
                if ch in ("/", "?", "#"):
                    cut = idx
                    break
            auth = rest[:cut]
            at_idx = auth.rfind("@")
            auth_norm = (auth[: at_idx + 1] + auth[at_idx + 1 :].lower()) if at_idx >= 0 else auth.lower()
            return raw[:colon].lower() + "://" + auth_norm + rest[cut:]
        return raw[:colon].lower() + raw[colon:]
    return raw


_JS_SIG_HELPERS = """
  const normWs = (s) => {
    const raw = String(s || '');
    let out = '';
    let inWs = true;
    for (let i = 0; i < raw.length; i += 1) {
      const c = raw.charCodeAt(i);
      const isWs = c <= 32 || c === 160 || (c >= 8192 && c <= 8202) || c === 8239 || c === 8287;
      if (isWs) {
        if (!inWs) { out += ' '; inWs = true; }
      } else {
        out += raw[i];
        inWs = false;
      }
    }
    return out.endsWith(' ') ? out.slice(0, -1) : out;
  };
  const normUrl = (u) => {
    const raw = String(u || '').trim();
    const colon = raw.indexOf(':');
    if (colon > 0) {
      const sc = raw.slice(0, colon);
      const c0 = sc.charCodeAt(0);
      let okSc = (c0 >= 65 && c0 <= 90) || (c0 >= 97 && c0 <= 122);
      for (let i = 1; okSc && i < sc.length; i += 1) {
        const cc = sc.charCodeAt(i);
        const isAlnum = (cc >= 65 && cc <= 90) || (cc >= 97 && cc <= 122) || (cc >= 48 && cc <= 57);
        if (!isAlnum && sc[i] !== '+' && sc[i] !== '-' && sc[i] !== '.') okSc = false;
      }
      if (okSc) {
        if (raw.slice(colon, colon + 3) === '://') {
          const rest = raw.slice(colon + 3);
          let cut = rest.length;
          for (let i = 0; i < rest.length; i += 1) {
            const c = rest[i];
            if (c === '/' || c === '?' || c === '#') { cut = i; break; }
          }
          const auth = rest.slice(0, cut);
          const atIdx = auth.lastIndexOf('@');
          const authNorm = atIdx >= 0 ? (auth.slice(0, atIdx + 1) + auth.slice(atIdx + 1).toLowerCase()) : auth.toLowerCase();
          return sc.toLowerCase() + '://' + authNorm + rest.slice(cut);
        }
        return sc.toLowerCase() + raw.slice(colon);
      }
    }
    return raw;
  };
  const fnv64 = (s) => {
    const str = String(s || '');
    let h = 0xcbf29ce484222325n;
    const prime = 0x100000001b3n;
    const mask = 0xffffffffffffffffn;
    if (typeof TextEncoder !== 'undefined') {
      const bytes = new TextEncoder().encode(str);
      for (let i = 0; i < bytes.length; i += 1) {
        h = ((h ^ BigInt(bytes[i])) * prime) & mask;
      }
      return h.toString(16).padStart(16, '0');
    }
    for (let i = 0; i < str.length; i += 1) {
      let cp = str.charCodeAt(i);
      if (cp >= 0xd800 && cp <= 0xdbff) {
        if (i + 1 < str.length) {
          const lo = str.charCodeAt(i + 1);
          if (lo >= 0xdc00 && lo <= 0xdfff) {
            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
            i += 1;
          } else {
            cp = 0xfffd;
          }
        } else {
          cp = 0xfffd;
        }
      } else if (cp >= 0xdc00 && cp <= 0xdfff) {
        cp = 0xfffd;
      }
      if (cp < 0x80) {
        h = ((h ^ BigInt(cp)) * prime) & mask;
      } else if (cp < 0x800) {
        h = ((h ^ BigInt(0xc0 | (cp >> 6))) * prime) & mask;
        h = ((h ^ BigInt(0x80 | (cp & 0x3f))) * prime) & mask;
      } else if (cp < 0x10000) {
        h = ((h ^ BigInt(0xe0 | (cp >> 12))) * prime) & mask;
        h = ((h ^ BigInt(0x80 | ((cp >> 6) & 0x3f))) * prime) & mask;
        h = ((h ^ BigInt(0x80 | (cp & 0x3f))) * prime) & mask;
      } else {
        h = ((h ^ BigInt(0xf0 | (cp >> 18))) * prime) & mask;
        h = ((h ^ BigInt(0x80 | ((cp >> 12) & 0x3f))) * prime) & mask;
        h = ((h ^ BigInt(0x80 | ((cp >> 6) & 0x3f))) * prime) & mask;
        h = ((h ^ BigInt(0x80 | (cp & 0x3f))) * prime) & mask;
      }
    }
    return h.toString(16).padStart(16, '0');
  };
  const isDisabled = (node) => {
    if (!node) return true;
    if (node.disabled) return true;
    if (node.getAttribute && String(node.getAttribute('aria-disabled') || '').trim().toLowerCase() === 'true') return true;
    try {
      if (typeof node.matches === 'function' && node.matches(':disabled')) return true;
    } catch (_) {}
    let cur = node.parentElement;
    while (cur) {
      if (cur.getAttribute && String(cur.getAttribute('aria-disabled') || '').trim().toLowerCase() === 'true') return true;
      const tg = String(cur.tagName || '').toLowerCase();
      if (tg === 'fieldset' && (cur.disabled || (cur.hasAttribute && cur.hasAttribute('disabled')) || (cur.getAttribute && cur.getAttribute('disabled') !== null))) {
        let inFirstLegend = false;
        const kids = cur.children || cur.childNodes;
        if (kids) {
          for (let li = 0; li < kids.length; li += 1) {
            const ch = kids[li];
            if (ch && String(ch.tagName || '').toLowerCase() === 'legend') {
              if (ch === node || (ch.contains && ch.contains(node))) inFirstLegend = true;
              break;
            }
          }
        }
        if (!inFirstLegend) return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };
  const isNativeFormDisabled = (node) => {
    if (!node) return true;
    if (node.disabled) return true;
    if (node.hasAttribute && node.hasAttribute('disabled')) return true;
    if (node.getAttribute && node.getAttribute('disabled') !== null) return true;
    try {
      if (typeof node.matches === 'function' && node.matches(':disabled')) return true;
    } catch (_) {}
    let cur = node.parentElement;
    while (cur) {
      const tg = String(cur.tagName || '').toLowerCase();
      if (tg === 'fieldset' && (cur.disabled || (cur.hasAttribute && cur.hasAttribute('disabled')) || (cur.getAttribute && cur.getAttribute('disabled') !== null))) {
        let inFirstLegend = false;
        const kids = cur.children || cur.childNodes;
        if (kids) {
          for (let li = 0; li < kids.length; li += 1) {
            const ch = kids[li];
            if (ch && String(ch.tagName || '').toLowerCase() === 'legend') {
              if (ch === node || (ch.contains && ch.contains(node))) inFirstLegend = true;
              break;
            }
          }
        }
        if (!inFirstLegend) return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };
  const nodeMeta = (node, snapCache, includeEditSig) => {
    const role = (node.getAttribute('role') || node.tagName.toLowerCase()).toLowerCase();
    const explicitLabel = (
      normWs(node.getAttribute('aria-label') || '') ||
      normWs(node.getAttribute('placeholder') || '') ||
      normWs(node.getAttribute('title') || '')
    ).slice(0, 70);
    const label = explicitLabel || normWs(node.innerText || node.textContent || '').slice(0, 70);
    const domId = String(node.id || '');
    const ownerForm = (el) => {
      if (!el) return null;
      const hasFormAttr = typeof el.hasAttribute === 'function'
        ? el.hasAttribute('form')
        : (el.getAttribute ? (el.getAttribute('form') !== null && el.getAttribute('form') !== undefined) : false);
      if (hasFormAttr) {
        const fa = el.getAttribute ? String(el.getAttribute('form') || '') : '';
        if (!fa) return null;
        if (typeof document !== 'undefined' && typeof document.getElementById === 'function') {
          const targetF = document.getElementById(fa);
          if (targetF && String(targetF.tagName || '').toLowerCase() === 'form') return targetF;
        }
        if (el.form && String(el.form.id || '') === fa) return el.form;
        return null;
      }
      if (el.form) return el.form;
      return (el.closest && el.closest('form')) || null;
    };
    const formEl = ownerForm(node);
    const formBase = formEl ? String(formEl.id || (formEl.getAttribute && formEl.getAttribute('name')) || '') : '';
    const ownFormAct = (node.getAttribute && node.getAttribute('formaction')) || '';
    const ownFormMeth = (node.getAttribute && node.getAttribute('formmethod')) || '';
    const formAct = String(ownFormAct || (formEl ? ((formEl.getAttribute && formEl.getAttribute('action')) || formEl.action || '') : ''));
    const formMeth = String(ownFormMeth || (formEl ? ((formEl.getAttribute && formEl.getAttribute('method')) || formEl.method || '') : '')).trim().toLowerCase();
    let hiddenSig = '';
    if (formEl) {
      const formHiddenCache = snapCache && snapCache.formHidden ? snapCache.formHidden : null;
      if (formHiddenCache && formHiddenCache.has(formEl)) {
        hiddenSig = formHiddenCache.get(formEl);
      } else {
        const isSubmittableCtrl = (h) => {
          if (!h) return false;
          const ht = String(h.tagName || '').toLowerCase();
          if (ht === 'textarea' || ht === 'select') return true;
          if (ht !== 'input') return false;
          const htype = String((h.getAttribute && h.getAttribute('type')) || h.type || 'text').trim().toLowerCase() || 'text';
          return htype !== 'button' && htype !== 'submit' && htype !== 'reset' && htype !== 'image';
        };
        const isCtrlHidden = (h, ht, htype) => {
          if (ht === 'input' && htype === 'hidden') return true;
          let curVis = h;
          let visDepth = 0;
          while (curVis && visDepth < 16) {
            visDepth += 1;
            if (curVis.hidden || (curVis.hasAttribute && curVis.hasAttribute('hidden')) || (curVis.getAttribute && curVis.getAttribute('hidden') !== null)) return true;
            if (curVis.style) {
              const sd = String(curVis.style.display || '').trim().toLowerCase();
              const sv = String(curVis.style.visibility || '').trim().toLowerCase();
              const so = String(curVis.style.opacity || '').trim();
              if (sd === 'none' || sv === 'hidden' || so === '0') return true;
            }
            const stRaw = String((curVis.getAttribute && curVis.getAttribute('style')) || '').toLowerCase().split(' ').join('').split('\\t').join('');
            if (stRaw && (stRaw.includes('display:none') || stRaw.includes('visibility:hidden') || stRaw.includes('opacity:0') || stRaw.includes('clip:rect(0'))) return true;
            if (curVis === formEl) break;
            curVis = curVis.parentElement;
          }
          if (typeof window !== 'undefined' && typeof window.getComputedStyle === 'function') {
            try {
              const cst = window.getComputedStyle(h);
              if (cst && (cst.display === 'none' || cst.visibility === 'hidden' || Number(cst.opacity) === 0)) return true;
            } catch (_) {}
          }
          if (typeof h.getBoundingClientRect === 'function') {
            try {
              const hr = h.getBoundingClientRect();
              if (hr && (hr.width < 2 || hr.height < 2 || hr.right <= 0 || hr.bottom <= 0)) return true;
            } catch (_) {}
          }
          return false;
        };
        let docCtrlIndex = snapCache ? snapCache.allDocHidden : null;
        if (!docCtrlIndex) {
          const allH = [];
          const seenDocH = typeof Set !== 'undefined' ? new Set() : null;
          const addDocH = (h) => {
            if (!isSubmittableCtrl(h)) return;
            if (seenDocH) {
              if (seenDocH.has(h)) return;
              seenDocH.add(h);
            } else if (allH.indexOf(h) >= 0) {
              return;
            }
            allH.push(h);
          };
          if (typeof document !== 'undefined' && typeof document.querySelectorAll === 'function') {
            try {
              const dq = document.querySelectorAll('input,textarea,select');
              for (let di = 0; di < dq.length; di += 1) addDocH(dq[di]);
            } catch (_) {}
          }
          if (!allH.length) {
            let walkBudget = 4096;
            const walkDoc = (curH, depthH) => {
              if (!curH || depthH > 24 || walkBudget <= 0) return;
              walkBudget -= 1;
              addDocH(curH);
              const hkids = curH.children || curH.childNodes;
              if (hkids && hkids.length) {
                for (let ki = 0; ki < hkids.length; ki += 1) walkDoc(hkids[ki], depthH + 1);
              }
            };
            const walkRoot = (typeof document !== 'undefined' && (document.body || document.documentElement)) || formEl;
            walkDoc(walkRoot, 0);
          }
          const byForm = typeof WeakMap !== 'undefined' ? new WeakMap() : null;
          if (byForm) {
            for (let ai = 0; ai < allH.length; ai += 1) {
              const hn = allH[ai];
              const ownF = ownerForm(hn);
              if (!ownF) continue;
              let bucket = byForm.get(ownF);
              if (!bucket) { bucket = []; byForm.set(ownF, bucket); }
              bucket.push(hn);
            }
            docCtrlIndex = byForm;
          } else {
            docCtrlIndex = allH;
          }
          if (snapCache) snapCache.allDocHidden = docCtrlIndex;
        }
        const ctrlNodes = [];
        const seenCtrl = typeof Set !== 'undefined' ? new Set() : null;
        const pushCtrl = (h) => {
          if (!isSubmittableCtrl(h)) return;
          if (ownerForm(h) !== formEl) return;
          if (seenCtrl) {
            if (seenCtrl.has(h)) return;
            seenCtrl.add(h);
          } else if (ctrlNodes.indexOf(h) >= 0) {
            return;
          }
          ctrlNodes.push(h);
        };
        if (typeof WeakMap !== 'undefined' && docCtrlIndex instanceof WeakMap) {
          const cachedList = docCtrlIndex.get(formEl) || [];
          for (let ci = 0; ci < cachedList.length; ci += 1) pushCtrl(cachedList[ci]);
        } else if (Array.isArray(docCtrlIndex)) {
          for (let ci = 0; ci < docCtrlIndex.length; ci += 1) pushCtrl(docCtrlIndex[ci]);
        }
        if (formEl.elements && formEl.elements.length) {
          for (let ei = 0; ei < formEl.elements.length; ei += 1) pushCtrl(formEl.elements[ei]);
        } else {
          let addedFq = false;
          if (typeof formEl.querySelectorAll === 'function') {
            try {
              const fq = formEl.querySelectorAll('input,textarea,select');
              for (let fi = 0; fi < fq.length; fi += 1) { pushCtrl(fq[fi]); addedFq = true; }
            } catch (_) {}
          }
          if (!addedFq) {
            let fBudget = 8192;
            const walkForm = (curF, depthF) => {
              if (!curF || depthF > 24 || fBudget <= 0) return;
              fBudget -= 1;
              pushCtrl(curF);
              const fkids = curF.children || curF.childNodes;
              if (fkids && fkids.length) {
                for (let ki = 0; ki < fkids.length; ki += 1) walkForm(fkids[ki], depthF + 1);
              }
            };
            walkForm(formEl, 0);
          }
        }
        const ctrlParts = [];
        for (let hi = 0; hi < ctrlNodes.length; hi += 1) {
          const hn = ctrlNodes[hi];
          // Only non-disabled submittable controls with a non-empty HTML `name` contribute to form submission!
          if (isNativeFormDisabled(hn)) continue;
          const hNameAttr = hn.getAttribute ? hn.getAttribute('name') : null;
          const hName = String(hNameAttr !== null && hNameAttr !== undefined ? hNameAttr : (hn.name || ''));
          if (!hName) continue;
          const ht = String(hn.tagName || '').toLowerCase();
          const htype = ht === 'input'
            ? (String((hn.getAttribute && hn.getAttribute('type')) || hn.type || 'text').trim().toLowerCase() || 'text')
            : ht;
          const isCheckable = ht === 'input' && (htype === 'checkbox' || htype === 'radio');
          const hid = isCtrlHidden(hn, ht, htype);
          if (isCheckable) {
            const hValProp = typeof hn.value === 'string' ? hn.value : null;
            const hValAttr = hn.getAttribute ? hn.getAttribute('value') : null;
            const hVal = hValProp !== null ? hValProp : (hValAttr !== null && hValAttr !== undefined ? String(hValAttr) : 'on');
            ctrlParts.push(JSON.stringify([hid ? 'HC' : 'C', hName, htype, hn.checked ? '1' : '0', hVal]));
          } else if (hid) {
            let hVal = '';
            if (ht === 'select' && hn.options && hn.options.length) {
              const isOptDisabled = (o) => {
                if (!o) return true;
                if (o.disabled || (o.hasAttribute && o.hasAttribute('disabled')) || (o.getAttribute && o.getAttribute('disabled') !== null)) return true;
                const p = o.parentElement;
                if (p && String(p.tagName || '').toLowerCase() === 'optgroup') {
                  if (p.disabled || (p.hasAttribute && p.hasAttribute('disabled')) || (p.getAttribute && p.getAttribute('disabled') !== null)) return true;
                }
                return false;
              };
              const selOpts = [];
              for (let oi = 0; oi < hn.options.length; oi += 1) {
                const opt = hn.options[oi];
                if (opt && opt.selected && !isOptDisabled(opt)) selOpts.push(String(opt.value !== undefined ? opt.value : (opt.text || '')));
              }
              hVal = JSON.stringify(selOpts);
            } else {
              const hValProp = typeof hn.value === 'string' ? hn.value : null;
              const hValAttr = hn.getAttribute ? hn.getAttribute('value') : null;
              hVal = hValProp !== null ? hValProp : (hValAttr !== null && hValAttr !== undefined ? String(hValAttr) : '');
            }
            ctrlParts.push(JSON.stringify(['H', hName, ht, htype, hVal]));
          } else {
            // Visible editable/select control: fingerprint submitted schema (name/tag/type) without mutable live text value
            // so typing into a visible input never breaks fill editSig while removing/renaming any control ALWAYS invalidates!
            ctrlParts.push(JSON.stringify(['V', hName, ht, htype]));
          }
        }
        hiddenSig = ctrlParts.length ? ('h:' + fnv64(JSON.stringify(ctrlParts))) : '';
        if (formHiddenCache) formHiddenCache.set(formEl, hiddenSig);
      }
    }
    const formHead = formAct ? (formBase + '@' + formAct) : formBase;
    const formHeadMeth = formMeth ? (formHead + ':' + formMeth) : formHead;
    const formId = hiddenSig ? (formHeadMeth + '#' + hiddenSig) : formHeadMeth;
    const textExcluding = (root, skip) => {
      if (!root || root === skip) return '';
      if (root.nodeType === 3) return String(root.nodeValue || root.textContent || '');
      if (root.childNodes && root.childNodes.length) {
        let acc = '';
        for (let ci = 0; ci < root.childNodes.length; ci += 1) {
          const sub = textExcluding(root.childNodes[ci], skip);
          if (sub) acc += (acc ? ' ' : '') + sub;
        }
        return acc;
      }
      return String(root.innerText || root.textContent || '');
    };
    const isRowLike = (cand) => {
      if (!cand || cand === document.body || cand === document.documentElement) return false;
      const tg = String(cand.tagName || '').toLowerCase();
      if (tg === 'tr' || tg === 'li' || tg === 'article' || tg === 'section' || tg === 'fieldset' || tg === 'dialog' || tg === 'details' || tg === 'figure' || tg === 'td' || tg === 'th' || tg === 'dd' || tg === 'dl') return true;
      const rl = String((cand.getAttribute && cand.getAttribute('role')) || '').toLowerCase();
      return rl === 'row' || rl === 'listitem' || rl === 'treeitem' || rl === 'gridcell' || rl === 'rowgroup' || rl === 'group' || rl === 'region' || rl === 'dialog' || rl === 'tabpanel' || rl === 'form';
    };
    const nodeTextSigCache = snapCache && snapCache.nodeTextSig ? snapCache.nodeTextSig : null;
    const ancHeadingCache = snapCache && snapCache.ancHeading ? snapCache.ancHeading : null;
    const cachedNodeTextSig = (rNode) => {
      if (!rNode) return '';
      if (nodeTextSigCache && nodeTextSigCache.has(rNode)) return nodeTextSigCache.get(rNode);
      const rt = normWs(rNode.innerText || rNode.textContent || '');
      const rSig = rt ? (rt.slice(0, 80) + '#' + fnv64(rt)) : '';
      if (nodeTextSigCache) nodeTextSigCache.set(rNode, rSig);
      return rSig;
    };
    const headingTags = { legend: 1, label: 1, figcaption: 1, summary: 1, h1: 1, h2: 1, h3: 1, h4: 1, h5: 1, h6: 1, th: 1, caption: 1 };
    const _H_B1 = 0x9e3779b185ebca87n;
    const _H_B2 = 0xc2b2ae3d27d4eb4fn;
    const _H_M = 0xffffffffffffffffn;
    const _hashToken = (t) => BigInt('0x' + fnv64(t));
    const _fmtHeadingSig = (prev80, cnt, h1, h2) => (
      cnt > 0
        ? (prev80.slice(0, 80) + '#' + cnt + ':' + h1.toString(16).padStart(16, '0') + h2.toString(16).padStart(16, '0'))
        : ''
    );
    const ancestorOwnHeadingSig = (anc, skip, pathChild) => {
      if (!anc || !anc.childNodes || !anc.childNodes.length) return '';
      const skipTag = skip ? String(skip.tagName || '').toLowerCase() : '';
      const skipHasNoText = Boolean(skip && !skip.isContentEditable && (skipTag === 'input' || (!skip.childNodes || !skip.childNodes.length)));
      if (ancHeadingCache) {
        let entry = ancHeadingCache.get(anc);
        if (!entry) {
          const items = [];
          const idxByNode = typeof Map !== 'undefined' ? new Map() : null;
          for (let ci = 0; ci < anc.childNodes.length; ci += 1) {
            const ch = anc.childNodes[ci];
            if (!ch) continue;
            let t = '';
            if (ch.nodeType === 3) {
              t = normWs(ch.nodeValue || ch.textContent || '');
            } else {
              const ctg = String(ch.tagName || '').toLowerCase();
              if (headingTags[ctg]) {
                t = normWs(ch.innerText || ch.textContent || '');
              }
            }
            if (t) {
              if (idxByNode) idxByNode.set(ch, items.length);
              items.push({ node: ch, t, v: _hashToken(t) });
            }
          }
          const K = items.length;
          const pref1 = new Array(K + 1);
          const pref2 = new Array(K + 1);
          const suff1 = new Array(K + 1);
          const suff2 = new Array(K + 1);
          const pow1 = new Array(K + 1);
          const pow2 = new Array(K + 1);
          pref1[0] = 0n; pref2[0] = 0n;
          pow1[0] = 1n; pow2[0] = 1n;
          let fullPrev = '';
          for (let i = 0; i < K; i += 1) {
            const vi = items[i].v;
            pref1[i + 1] = (pref1[i] * _H_B1 + vi) & _H_M;
            pref2[i + 1] = (pref2[i] * _H_B2 + vi) & _H_M;
            pow1[i + 1] = (pow1[i] * _H_B1) & _H_M;
            pow2[i + 1] = (pow2[i] * _H_B2) & _H_M;
            if (fullPrev.length < 80) fullPrev += (fullPrev ? ' ' : '') + items[i].t;
          }
          suff1[K] = 0n; suff2[K] = 0n;
          for (let i = K - 1; i >= 0; i -= 1) {
            const vi = items[i].v;
            const rlen = K - 1 - i;
            suff1[i] = (vi * pow1[rlen] + suff1[i + 1]) & _H_M;
            suff2[i] = (vi * pow2[rlen] + suff2[i + 1]) & _H_M;
          }
          entry = {
            items,
            idxByNode,
            K,
            pref1,
            pref2,
            suff1,
            suff2,
            pow1,
            pow2,
            fullSig: _fmtHeadingSig(fullPrev, K, pref1[K], pref2[K]),
          };
          ancHeadingCache.set(anc, entry);
        }
        if (!skip || entry.K === 0) return entry.fullSig;
        if (entry.idxByNode) {
          let slot = -1;
          let isDirectSkip = false;
          if (entry.idxByNode.has(skip)) {
            slot = entry.idxByNode.get(skip);
            isDirectSkip = true;
          } else if (pathChild && entry.idxByNode.has(pathChild)) {
            if (skipHasNoText) return entry.fullSig;
            slot = entry.idxByNode.get(pathChild);
          } else {
            return entry.fullSig;
          }
          const midT = isDirectSkip ? '' : normWs(textExcluding(pathChild, skip));
          if (!isDirectSkip && midT === entry.items[slot].t) return entry.fullSig;
          const rlen = entry.K - 1 - slot;
          let h1, h2, cnt;
          if (midT) {
            const mv = _hashToken(midT);
            h1 = (((entry.pref1[slot] * _H_B1 + mv) & _H_M) * entry.pow1[rlen] + entry.suff1[slot + 1]) & _H_M;
            h2 = (((entry.pref2[slot] * _H_B2 + mv) & _H_M) * entry.pow2[rlen] + entry.suff2[slot + 1]) & _H_M;
            cnt = entry.K;
          } else {
            h1 = (entry.pref1[slot] * entry.pow1[rlen] + entry.suff1[slot + 1]) & _H_M;
            h2 = (entry.pref2[slot] * entry.pow2[rlen] + entry.suff2[slot + 1]) & _H_M;
            cnt = entry.K - 1;
          }
          let prev80 = '';
          for (let i = 0; i < entry.K && prev80.length < 80; i += 1) {
            const seg = i === slot ? midT : entry.items[i].t;
            if (seg) prev80 += (prev80 ? ' ' : '') + seg;
          }
          return _fmtHeadingSig(prev80, cnt, h1, h2);
        }
      }
      let h1 = 0n;
      let h2 = 0n;
      let cnt = 0;
      let prev80 = '';
      for (let ci = 0; ci < anc.childNodes.length; ci += 1) {
        const ch = anc.childNodes[ci];
        if (!ch || ch === skip) continue;
        let t = '';
        if (ch.nodeType === 3) {
          t = normWs(ch.nodeValue || ch.textContent || '');
        } else {
          const ctg = String(ch.tagName || '').toLowerCase();
          if (headingTags[ctg]) {
            t = (skipHasNoText || (pathChild && ch !== pathChild))
              ? normWs(ch.innerText || ch.textContent || '')
              : normWs(textExcluding(ch, skip));
          }
        }
        if (t) {
          const tv = _hashToken(t);
          h1 = (h1 * _H_B1 + tv) & _H_M;
          h2 = (h2 * _H_B2 + tv) & _H_M;
          cnt += 1;
          if (prev80.length < 80) prev80 += (prev80 ? ' ' : '') + t;
        }
      }
      return _fmtHeadingSig(prev80, cnt, h1, h2);
    };
    const seenAns = [];
    const seenSet = typeof Set !== 'undefined' ? new Set() : null;
    const pushNode = (cand) => {
      if (!cand || cand === document.body || cand === document.documentElement) return;
      if (seenSet) {
        if (seenSet.has(cand)) return;
        seenSet.add(cand);
      } else if (seenAns.indexOf(cand) >= 0) {
        return;
      }
      seenAns.push(cand);
    };
    pushNode(node);
    const rowEl = (node.closest && node.closest('tr,li,[role="row"],[role="listitem"],article,fieldset')) || ((node.parentElement && node.parentElement !== document.body && node.parentElement !== document.documentElement) ? node.parentElement : null);
    pushNode(rowEl);
    let curAnc = node.parentElement;
    while (curAnc && curAnc !== document.body && curAnc !== document.documentElement) {
      pushNode(curAnc);
      curAnc = curAnc.parentElement;
    }
    const rowChain = [];
    for (let ri = 0; ri < seenAns.length; ri += 1) {
      if (isRowLike(seenAns[ri])) rowChain.push(seenAns[ri]);
    }
    if (!rowChain.length && rowEl) rowChain.push(rowEl);
    const rowTextParts = [];
    const editRowParts = [];
    const needEditRow = Boolean(includeEditSig !== false && node.isContentEditable);
    const hasNonFormRowCtx = (() => {
      for (let ri = 0; ri < rowChain.length; ri += 1) {
        const rn = rowChain[ri];
        if (!rn || rn === node) continue;
        const rtg = String(rn.tagName || '').toLowerCase();
        const rrl = String((rn.getAttribute && rn.getAttribute('role')) || '').toLowerCase();
        if (rtg === 'form' || rrl === 'form') continue;
        if (isRowLike(rn) && cachedNodeTextSig(rn)) return true;
      }
      return false;
    })();
    for (let ri = 0; ri < rowChain.length; ri += 1) {
      const rNode = rowChain[ri];
      const rtSig = cachedNodeTextSig(rNode);
      if (rtSig) rowTextParts.push('r' + ri + ':' + rtSig);
      if (needEditRow && rNode !== node) {
        const et = normWs(textExcluding(rNode, node));
        if (et) editRowParts.push('r' + ri + ':' + et.slice(0, 80) + '#' + fnv64(et));
      }
    }
    for (let ai = 1; ai < seenAns.length; ai += 1) {
      const ancN = seenAns[ai];
      const pathCh = seenAns[ai - 1];
      const htSig = ancestorOwnHeadingSig(ancN, node, pathCh);
      if (htSig) {
        rowTextParts.push('h' + ai + ':' + htSig);
        if (needEditRow) editRowParts.push('h' + ai + ':' + htSig);
      }
    }
    const rawRowCtx = rowTextParts.join(' || ');
    const rowCtx = rawRowCtx ? (rawRowCtx.slice(0, 80) + '#' + fnv64(rawRowCtx)) : '';
    const dp = [];
    const editDp = [];
    const editAriaAllow = {
      'aria-label': 1, 'aria-labelledby': 1, 'aria-rowindex': 1, 'aria-colindex': 1,
      'aria-posinset': 1, 'aria-setsize': 1, 'aria-level': 1, 'aria-controls': 1, 'aria-owns': 1,
    };
    const isMutableSelfDataAttr = (anm) => {
      const low = String(anm || '').toLowerCase();
      if (!low.startsWith('data-')) return false;
      const tail = low.slice(5);
      const exactMutable = {
        valid: 1, invalid: 1, validity: 1, dirty: 1, touched: 1, pristine: 1,
        empty: 1, filled: 1, focus: 1, focused: 1, active: 1, hover: 1, hovered: 1,
        error: 1, errors: 1, state: 1, status: 1, validation: 1, validated: 1,
        'has-value': 1, hasvalue: 1, 'has-error': 1, haserror: 1, 'has-errors': 1, haserrors: 1,
        'error-message': 1, errormessage: 1, 'validation-state': 1, 'validation-status': 1,
        'validation-error': 1, 'validation-message': 1, 'field-state': 1, 'input-state': 1,
        'form-state': 1, modified: 1, changed: 1,
      };
      if (exactMutable[tail]) return true;
      const parts = [];
      let curTok = '';
      for (let ci = 0; ci < tail.length; ci += 1) {
        const ch = tail[ci];
        if (ch === '-' || ch === '_') {
          if (curTok) { parts.push(curTok); curTok = ''; }
        } else {
          curTok += ch;
        }
      }
      if (curTok) parts.push(curTok);
      const idTokens = {
        id: 1, record: 1, item: 1, row: 1, user: 1, order: 1, account: 1,
        target: 1, action: 1, key: 1, value: 1, name: 1, index: 1, idx: 1, testid: 1,
      };
      for (let pi = 0; pi < parts.length; pi += 1) {
        if (idTokens[parts[pi]]) return false;
      }
      const ephemeralTokens = {
        valid: 1, invalid: 1, validity: 1, validation: 1, validated: 1,
        error: 1, errors: 1, dirty: 1, touched: 1, pristine: 1,
        focused: 1, hovered: 1, submitting: 1, loading: 1,
      };
      for (let pi = 0; pi < parts.length; pi += 1) {
        if (ephemeralTokens[parts[pi]]) return true;
      }
      return false;
    };
    const nodeTag = String(node.tagName || '').toLowerCase();
    const nonTextTypesMeta = ['button', 'submit', 'reset', 'checkbox', 'radio', 'file', 'image', 'hidden', 'range', 'color'];
    const isTextEditableNode = (
      nodeTag === 'textarea' ||
      Boolean(node.isContentEditable) ||
      (nodeTag === 'input' && !nonTextTypesMeta.includes(String(node.type || 'text').toLowerCase()))
    );
    const nodeTypeAttr = node.getAttribute ? node.getAttribute('type') : null;
    const rawTypeVal = String(nodeTypeAttr !== null && nodeTypeAttr !== undefined ? nodeTypeAttr : (node.type || '')).trim().toLowerCase();
    const effTypeVal = nodeTag === 'input' ? (rawTypeVal || 'text') : rawTypeVal;
    const isIdentifyingDataAttr = (anmLow) => {
      if (!anmLow.startsWith('data-')) return false;
      const tail = anmLow.slice(5);
      const parts = [];
      let curTok = '';
      for (let ci = 0; ci < tail.length; ci += 1) {
        const ch = tail[ci];
        if (ch === '-' || ch === '_') {
          if (curTok) { parts.push(curTok); curTok = ''; }
        } else {
          curTok += ch;
        }
      }
      if (curTok) parts.push(curTok);
      if (!parts.length) return false;
      const nonIdSuffixes = {
        type: 1, kind: 1, category: 1, format: 1, variant: 1, role: 1,
        class: 1, style: 1, size: 1, theme: 1, mode: 1, state: 1, status: 1,
        valid: 1, invalid: 1, error: 1, errors: 1, group: 1, scope: 1,
      };
      if (nonIdSuffixes[parts[parts.length - 1]]) return false;
      const strongDataTokens = {
        id: 1, testid: 1, cy: 1, qa: 1, key: 1, name: 1, row: 1, item: 1,
        record: 1, order: 1, user: 1, account: 1, action: 1, target: 1, index: 1, idx: 1,
        slug: 1, ref: 1, code: 1, uid: 1, uuid: 1, sku: 1, product: 1, entity: 1, handle: 1,
      };
      for (let pi = 0; pi < parts.length; pi += 1) {
        if (strongDataTokens[parts[pi]]) return true;
      }
      return false;
    };
    const isHiddenInput = nodeTag === 'input' && effTypeVal === 'hidden';
    const isNonFormRowAnc = (an) => {
      if (!an) return false;
      const atg = String(an.tagName || '').toLowerCase();
      const arl = String((an.getAttribute && an.getAttribute('role')) || '').toLowerCase();
      if (atg === 'form' || arl === 'form') return false;
      return isRowLike(an);
    };
    let hasStrongIdentity = Boolean(domId || hasNonFormRowCtx);
    const countEditDp = [];
    if (effTypeVal) {
      const tTok = 'prop_type=' + effTypeVal;
      dp.push(tTok);
      editDp.push(tTok);
      if (nodeTag !== 'input') countEditDp.push(tTok);
      // Control type (`text`, `email`, `number`, etc.) alone is a category, NOT unique structural identity!
    }
    const fmAttr = node.getAttribute ? node.getAttribute('formmethod') : null;
    const fmVal = String(fmAttr !== null && fmAttr !== undefined ? fmAttr : (node.formMethod || '')).trim().toLowerCase();
    if (fmVal) {
      const fmTok = 'prop_formmethod=' + fmVal;
      dp.push(fmTok);
      editDp.push(fmTok);
      countEditDp.push(fmTok);
      hasStrongIdentity = true;
    }
    const faAttr = node.getAttribute ? node.getAttribute('formaction') : null;
    const faVal = String(faAttr !== null && faAttr !== undefined ? faAttr : (node.formAction || '')).trim();
    if (faVal) {
      const faTok = 'prop_formaction=' + faVal;
      dp.push(faTok);
      editDp.push(faTok);
      countEditDp.push(faTok);
      hasStrongIdentity = true;
    }
    if (!isTextEditableNode) {
      const btnValAttr = node.getAttribute ? node.getAttribute('value') : null;
      const btnValProp = typeof node.value === 'string' ? node.value : '';
      const btnVal = btnValAttr !== null && btnValAttr !== undefined ? String(btnValAttr) : btnValProp;
      if (btnVal) {
        const valTok = 'val=' + btnVal;
        dp.push(valTok);
        editDp.push(valTok);
        if (!isHiddenInput) countEditDp.push(valTok);
        hasStrongIdentity = true;
      }
    }
    for (let ni = 0; ni < seenAns.length; ni += 1) {
      const an = seenAns[ni];
      const pref = ni === 0 ? '' : ('a' + ni + ':');
      const ancCanIdentify = ni === 0 || isNonFormRowAnc(an);
      if (an && an.id && ni > 0) {
        const idTok = pref + 'id=' + String(an.id);
        dp.push(idTok);
        editDp.push(idTok);
        countEditDp.push(idTok);
        if (ancCanIdentify) hasStrongIdentity = true;
      }
      if (an && an.attributes) {
        const attrPairs = [];
        for (let ai = 0; ai < an.attributes.length; ai += 1) {
          const anm = String(an.attributes[ai].name || '');
          const anmLow = anm.toLowerCase();
          // Skip self `type` (covered canonically by `prop_type=`) and `form` (covered canonically by `ownerForm`/`formId`)!
          if (ni === 0 && (anmLow === 'type' || anmLow === 'form')) continue;
          const isStructAttr = (
            anmLow.startsWith('data-') ||
            anmLow === 'id' ||
            anmLow === 'role' ||
            anmLow === 'type' ||
            anmLow === 'href' ||
            anmLow === 'action' ||
            anmLow === 'formaction' ||
            anmLow === 'formmethod' ||
            anmLow === 'formenctype' ||
            anmLow === 'formtarget' ||
            anmLow === 'method' ||
            anmLow === 'src' ||
            anmLow === 'for' ||
            anmLow === 'name' ||
            anmLow === 'title' ||
            anmLow === 'placeholder' ||
            (ni === 0 && !isTextEditableNode && anmLow === 'value')
          );
          const isAria = anmLow.startsWith('aria-');
          if (isStructAttr || isAria) {
            const avalRaw = String(an.attributes[ai].value || '');
            // Skip ALL empty/whitespace-only attributes so empty `title=""` / `placeholder=""` / `id=""` never perturb signatures!
            if (!avalRaw.trim()) continue;
            attrPairs.push([anmLow, avalRaw, isAria]);
          }
        }
        attrPairs.sort((a, b) => (a[0] < b[0] ? -1 : (a[0] > b[0] ? 1 : (a[1] < b[1] ? -1 : (a[1] > b[1] ? 1 : 0)))));
        for (let ai = 0; ai < attrPairs.length; ai += 1) {
          const anmLow = attrPairs[ai][0];
          const aval = attrPairs[ai][1];
          const isAria = attrPairs[ai][2];
          const tok = pref + anmLow + '=' + aval;
          dp.push(tok);
          const includeInEdit = isAria
            ? Boolean(editAriaAllow[anmLow])
            : !isMutableSelfDataAttr(anmLow);
          if (includeInEdit) {
            editDp.push(tok);
            if (!(ni === 0 && isHiddenInput && anmLow === 'value')) countEditDp.push(tok);
            if (ancCanIdentify) {
              const confersId = (
                anmLow === 'id' ||
                anmLow === 'name' ||
                anmLow === 'for' ||
                anmLow === 'href' ||
                anmLow === 'src' ||
                anmLow === 'formaction' ||
                anmLow === 'aria-label' ||
                anmLow === 'aria-labelledby' ||
                anmLow === 'placeholder' ||
                anmLow === 'title' ||
                (ni === 0 && !isTextEditableNode && anmLow === 'value') ||
                isIdentifyingDataAttr(anmLow)
              );
              if (confersId) hasStrongIdentity = true;
            }
          }
        }
      }
    }
    const rawData = dp.join('|');
    const dataSig = rawData ? (rawData.slice(0, 64) + '#' + fnv64(rawData)) : '';
    const rawEditData = editDp.join('|');
    const editDataSig = rawEditData ? (rawEditData.slice(0, 64) + '#' + fnv64(rawEditData)) : '';
    const rawCountData = countEditDp.join('|');
    const countDataSig = rawCountData ? (rawCountData.slice(0, 64) + '#' + fnv64(rawCountData)) : '';
    const sig = domId + '|' + formId + '|' + role + '|' + label + '|' + rowCtx + '|' + dataSig;
    const editLabel = node.isContentEditable ? explicitLabel : label;
    const rawOtherEdit = editRowParts.join(' || ');
    const editRowCtx = node.isContentEditable
      ? (rawOtherEdit ? (rawOtherEdit.slice(0, 80) + '#' + fnv64(rawOtherEdit)) : '')
      : rowCtx;
    const editSig = domId + '|' + formId + '|' + role + '|' + editLabel + '|' + editRowCtx + '|' + editDataSig;
    return {role, label, domId, formId, rowCtx, dataSig, editDataSig, countDataSig, sig, editSig, hasIdentity: hasStrongIdentity};
  };
"""


def _build_dom_snapshot_js(ref_prefix: str) -> str:
    return f"""(() => {{
  const refPrefix = {json.dumps(ref_prefix)};
{_JS_SIG_HELPERS}
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const sel = 'a,button,input,textarea,select,[role="button"],[role="link"],[role="tab"],[role="textbox"],[role="menuitem"],[role="checkbox"],[role="radio"],[contenteditable="true"]';
  const nodes = Array.from(document.querySelectorAll(sel));
  const docRnCounts = Object.create(null);
  const docStructCounts = Object.create(null);
  const metaCache = typeof WeakMap !== 'undefined' ? new WeakMap() : null;
  const snapCache = {{
    formHidden: typeof WeakMap !== 'undefined' ? new WeakMap() : null,
    allDocHidden: null,
    nodeTextSig: typeof WeakMap !== 'undefined' ? new WeakMap() : null,
    ancHeading: typeof WeakMap !== 'undefined' ? new WeakMap() : null,
  }};
  for (let ni = 0; ni < nodes.length; ni += 1) {{
    const nel = nodes[ni];
    if (!nel || nel.isConnected === false) continue;
    const nm = nodeMeta(nel, snapCache, false);
    if (metaCache) metaCache.set(nel, nm);
    const rnk = JSON.stringify([nm.role, nm.label]);
    docRnCounts[rnk] = (docRnCounts[rnk] || 0) + 1;
    const stk = JSON.stringify([nm.role, nm.label, nm.domId, nm.formId, nm.rowCtx, nm.countDataSig]);
    docStructCounts[stk] = (docStructCounts[stk] || 0) + 1;
  }}
  const items = [];
  window.__glideRefs = {{}};
  window.__glideRefSigs = {{}};
  window.__glideRefUrls = {{}};
  if (!window.__glideNodeIds) {{ window.__glideNodeIds = new WeakMap(); window.__glideNodeSeq = 0; }}
  if (!window.__glideDocId) {{ window.__glideDocId = Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 10); }}
  const docId = window.__glideDocId;
  const snapUrl = String(location.href || '');
  let idx = 1;
  for (const el of nodes) {{
    if (items.length >= 80) break;
    const etag = String(el.tagName || '').toLowerCase();
    const etype = String((el.getAttribute && el.getAttribute('type')) || el.type || '').trim().toLowerCase();
    if (etag === 'input' && etype === 'hidden') continue;
    const st = window.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6) continue;
    if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;
    const meta = (metaCache && metaCache.get(el)) || nodeMeta(el, snapCache, false);
    const val = (typeof el.value === 'string' ? el.value : '').slice(0, 60);
    if (!meta.label && !val && meta.role !== 'input' && meta.role !== 'textarea') continue;
    let nid = window.__glideNodeIds.get(el);
    if (!nid) {{ window.__glideNodeSeq += 1; nid = 'n' + window.__glideNodeSeq; window.__glideNodeIds.set(el, nid); }}
    const ref = refPrefix + 'e' + idx;
    idx += 1;
    window.__glideRefs[ref] = el;
    window.__glideRefSigs[ref] = meta.sig;
    window.__glideRefUrls[ref] = snapUrl;
    const rnk = JSON.stringify([meta.role, meta.label]);
    const stk = JSON.stringify([meta.role, meta.label, meta.domId, meta.formId, meta.rowCtx, meta.countDataSig]);
    items.push({{
      ref,
      doc_id: docId,
      node_id: docId + ':' + nid,
      dom_id: meta.domId,
      form_id: meta.formId,
      row_ctx: meta.rowCtx,
      data_sig: meta.editDataSig,
      has_identity: Boolean(meta.hasIdentity),
      doc_rn_count: docRnCounts[rnk] || 1,
      doc_struct_count: docStructCounts[stk] || 1,
      role: meta.role,
      name: meta.label,
      value: val,
      x: Math.round(r.left + r.width / 2),
      y: Math.round(r.top + r.height / 2),
      w: Math.round(r.width),
      h: Math.round(r.height),
    }});
  }}
  const textPreview = normWs(document.body ? (document.body.innerText || '') : '').slice(0, 1200);
  return {{
    url: snapUrl,
    title: document.title || '',
    viewport: [vw, vh],
    items,
    text_preview: textPreview,
  }};
}})()"""


def _cdp_candidates() -> list[str]:
    out: list[str] = []
    env_url = (os.environ.get("GLIDE_CDP_URL") or os.environ.get("LEXMOUNT_CDP_URL") or "").strip().rstrip("/")
    if env_url:
        out.append(env_url)
    for port in (9222, 9223, 9229):
        u = f"http://127.0.0.1:{port}"
        if u not in out:
            out.append(u)
    return out


class BrowserCDP:
    """Fast on-demand Chromium CDP client with strict tab-bound refs and dispatch gating."""

    def __init__(self) -> None:
        self._http = httpx.AsyncClient(timeout=2.5, trust_env=False)
        self._cached_base: str | None = None
        self._ref_page_map: dict[str, str] = {}
        self._ref_meta: dict[str, dict[str, Any]] = {}
        self._tab_info: dict[str, tuple[str, str]] = {}
        self._seen_exact_titles: dict[str, set[str]] = {}
        self._seen_exact_urls: dict[str, set[str]] = {}
        self._seen_trunc_titles: dict[str, set[str]] = {}
        self._seen_trunc_urls: dict[str, set[str]] = {}
        self._seen_tab_ids: set[str] = set()
        self._tab_history: dict[str, set[tuple[str, str]]] = {}
        self._query_owners: dict[str, set[str]] = {}
        self._rejected_ref_tabs: set[tuple[str, str]] = set()
        self._last_default_tab_id: str = ""
        self._last_discovery_ok: bool = False
        self._snap_seq: int = 0

    def _record_seen_tab(self, pg_id: str, *, title: str = "", url: str = "") -> None:
        if not pg_id:
            return
        self._seen_tab_ids.add(pg_id.lower())
        if len(pg_id) >= 12:
            self._seen_tab_ids.add(pg_id[:12].lower())
        if title:
            tl = title.strip().lower()
            if tl:
                self._seen_exact_titles.setdefault(tl, set()).add(pg_id)
            if len(title) > 80:
                trunc_t = title[:80].strip().lower()
                if trunc_t:
                    self._seen_trunc_titles.setdefault(trunc_t, set()).add(pg_id)
        if url:
            ul = _norm_url(url)
            if ul:
                self._seen_exact_urls.setdefault(ul, set()).add(pg_id)
            if len(url) > 180:
                trunc_u = _norm_url(url[:180])
                if trunc_u:
                    self._seen_trunc_urls.setdefault(trunc_u, set()).add(pg_id)
        if title or url:
            self._tab_history.setdefault(pg_id, set()).add((title.strip().lower(), url.strip()))

    def _lookup_known_tab(self, tab_q: str) -> tuple[str, str]:
        """Resolve unambiguous known tab identity from `_tab_info` when `/json/list` temporarily fails."""
        q_raw = (tab_q or "").strip()
        if not q_raw:
            def_id = self._last_default_tab_id
            if def_id and def_id in self._tab_info:
                return def_id, str(self._tab_info[def_id][1] or "")
            return "", ""
        q = q_raw.lower()
        q_url = _norm_url(q_raw)
        q_own_key = q_url if has_url_scheme(q_raw) else (q_raw if ("/" in q_raw or "?" in q_raw or "#" in q_raw) else q)

        def _pin(tid_v: str) -> tuple[str, str]:
            self._query_owners.setdefault(q_own_key, set()).add(tid_v)
            return tid_v, str(self._tab_info[tid_v][1] or "")

        exact_id = [tid for tid in self._tab_info if tid.lower() == q or (len(q) == 12 and tid.lower().startswith(q))]
        if len(exact_id) == 1:
            return _pin(exact_id[0])
        exact_u = [tid for tid, (_, tu) in self._tab_info.items() if _norm_url(tu) == q_url]
        if len(exact_u) == 1:
            return _pin(exact_u[0])
        exact_t = [tid for tid, (tt, _) in self._tab_info.items() if tt.strip().lower() == q]
        if len(exact_t) == 1:
            return _pin(exact_t[0])
        pref_id = [tid for tid in self._tab_info if tid.lower().startswith(q)]
        if len(pref_id) == 1:
            return _pin(pref_id[0])
        sub_tu = [
            tid
            for tid, (tt, tu) in self._tab_info.items()
            if q in tt.strip().lower() or q_raw in tu.strip()
        ]
        if len(sub_tu) == 1:
            return _pin(sub_tu[0])
        return "", ""

    async def close(self) -> None:
        await self._http.aclose()

    async def _discover_pages(self, *, update_cache: bool = True) -> tuple[str | None, list[dict[str, Any]]]:
        bases = ([self._cached_base] if self._cached_base else []) + [
            b for b in _cdp_candidates() if b != self._cached_base
        ]
        for base in bases:
            try:
                r = await self._http.get(f"{base}/json/list", timeout=0.35)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, list):
                        pages = [
                            t
                            for t in data
                            if isinstance(t, dict)
                            and t.get("type") == "page"
                            and t.get("webSocketDebuggerUrl")
                            and not str(t.get("url") or "").startswith("devtools://")
                        ]
                        self._cached_base = base
                        self._last_discovery_ok = True
                        if update_cache:
                            if pages:
                                self._last_default_tab_id = str(pages[0].get("id") or "")
                            for pg in pages:
                                pid_s = str(pg.get("id") or "")
                                if pid_s:
                                    prev_t_d, prev_u_d = self._tab_info.get(pid_s, ("", ""))
                                    self._tab_info[pid_s] = (
                                        str(pg.get("title") or "") or prev_t_d,
                                        str(pg.get("url") or "") or prev_u_d,
                                    )
                        return base, pages
            except Exception:
                continue
        if update_cache:
            self._cached_base = None
            self._last_discovery_ok = False
        return None, []

    def _open_ws(self, ws_url: str):
        """Open one CDP WebSocket connection (clean single transport seam)."""
        return websockets.connect(ws_url, open_timeout=1.5, close_timeout=0.5, max_size=8 * 1024 * 1024)

    async def _cdp_batch(
        self,
        ws_url: str,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        timeout: float = 4.0,
        before_each: Callable[[], Awaitable[bool]] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute one or more CDP commands on a single WS session, re-checking `before_each` right before every send.

        Arms paired release (`mouseReleased` / `keyUp`) as soon as `ws.send` transmits a press/down
        event — BEFORE awaiting `ws.recv()` — so cancellation mid-ACK never leaves a button/key stuck.
        """
        results: list[dict[str, Any]] = []
        async with self._open_ws(ws_url) as ws:
            seq = 0
            pending_release: tuple[str, dict[str, Any]] | None = None

            async def _send_one(
                method: str,
                params: dict[str, Any],
                *,
                release_on_send: tuple[str, dict[str, Any]] | None = None,
                is_release_send: bool = False,
            ) -> dict[str, Any]:
                nonlocal seq, pending_release
                seq += 1
                my_id = seq
                payload = json.dumps({"id": my_id, "method": method, "params": params})
                if is_release_send:
                    pending_release = None
                    send_task = asyncio.ensure_future(ws.send(payload))
                    try:
                        await asyncio.shield(send_task)
                    except asyncio.CancelledError:
                        try:
                            await asyncio.wait_for(send_task, timeout=0.5)
                        except Exception:
                            pass
                        raise
                else:
                    # Arm paired release BEFORE `await ws.send(...)` so cancellation during send draining
                    # after peer receipt of press/keyDown ALWAYS emits matching release!
                    if release_on_send is not None:
                        pending_release = release_on_send
                    await ws.send(payload)
                deadline = asyncio.get_running_loop().time() + timeout
                while True:
                    rem = deadline - asyncio.get_running_loop().time()
                    if rem <= 0:
                        raise TimeoutError(f"CDP {method} timed out")
                    raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                    msg = json.loads(raw)
                    if msg.get("id") == my_id:
                        if msg.get("error"):
                            raise RuntimeError(str(msg["error"].get("message") or msg["error"]))
                        return msg.get("result") or {}

            try:
                for method, params in calls:
                    is_release = (
                        (method == "Input.dispatchMouseEvent" and params.get("type") == "mouseReleased")
                        or (method == "Input.dispatchKeyEvent" and params.get("type") == "keyUp")
                    )
                    if not is_release and before_each is not None and not await before_each():
                        raise InterruptedError("aborted")
                    rel_pair: tuple[str, dict[str, Any]] | None = None
                    if method == "Input.dispatchMouseEvent" and params.get("type") == "mousePressed":
                        rel_pair = ("Input.dispatchMouseEvent", {**params, "type": "mouseReleased"})
                    elif method == "Input.dispatchKeyEvent" and params.get("type") == "keyDown":
                        rel_pair = ("Input.dispatchKeyEvent", {**params, "type": "keyUp"})
                    res = await _send_one(method, params, release_on_send=rel_pair, is_release_send=is_release)
                    results.append(res)
            finally:
                if pending_release is not None:
                    rel_m, rel_p = pending_release
                    pending_release = None
                    try:
                        seq += 1
                        await asyncio.shield(
                            asyncio.wait_for(
                                ws.send(json.dumps({"id": seq, "method": rel_m, "params": rel_p})),
                                timeout=0.5,
                            )
                        )
                    except Exception:
                        pass
        return results

    async def _cdp_call(
        self,
        ws_url: str,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 4.0,
        before_send: Callable[[], Awaitable[bool]] | None = None,
    ) -> dict[str, Any]:
        out = await self._cdp_batch(ws_url, [(method, params or {})], timeout=timeout, before_each=before_send)
        return out[0] if out else {}

    async def _cdp_eval(
        self,
        ws_url: str,
        expr: str,
        *,
        before_send: Callable[[], Awaitable[bool]] | None = None,
    ) -> Any:
        res = await self._cdp_call(
            ws_url,
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
            before_send=before_send,
        )
        if res.get("exceptionDetails"):
            exc = res["exceptionDetails"].get("exception") or {}
            raise RuntimeError(str(exc.get("description") or res["exceptionDetails"].get("text") or "JS error"))
        return (res.get("result") or {}).get("value")

    async def _pick_page(self, tab_query: str = "", *, allow_url_update: bool = True) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        try:
            base, pages = await self._discover_pages(update_cache=allow_url_update)
        except TypeError:
            base, pages = await self._discover_pages()
        self._last_discovery_ok = base is not None
        if not pages:
            return None, []
        self._last_default_tab_id = str(pages[0].get("id") or "")
        for pg in pages:
            pg_id = str(pg.get("id") or "")
            if pg_id:
                prev_t, prev_u = self._tab_info.get(pg_id, ("", ""))
                t_title = str(pg.get("title") or "") or prev_t
                t_url = (str(pg.get("url") or "") or prev_u) if (allow_url_update or not prev_u) else prev_u
                self._tab_info[pg_id] = (t_title, t_url)
                self._record_seen_tab(pg_id, title=str(pg.get("title") or ""), url=str(pg.get("url") or ""))
        live_ids = {str(p.get("id") or "") for p in pages if p.get("id")}
        q_raw = tab_query.strip()
        q = q_raw.lower()
        q_url = _norm_url(q_raw)
        if q:
            q_own_key = q_url if has_url_scheme(q_raw) else (q_raw if ("/" in q_raw or "?" in q_raw or "#" in q_raw) else q)

            def _accept_q(cand: dict[str, Any], *, by_id: bool = False) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
                cid = str(cand.get("id") or "")
                prev_own = self._query_owners.get(q_own_key)
                if prev_own and cid not in prev_own:
                    return None, pages
                if not by_id and cid:
                    # Reject a sibling that mutated into matching `q` (e.g. "Settings" -> "Orders")
                    # whenever another tab in `_tab_history` previously matched `q`!
                    cand_hist = self._tab_history.get(cid, set())
                    cand_had_non_match = any(
                        ht != q and _norm_url(hu) != q_url and (q not in ht) and (q_raw not in hu)
                        for ht, hu in cand_hist
                    )
                    if cand_had_non_match:
                        other_hist_owners = {
                            tid
                            for tid, pairs in self._tab_history.items()
                            if tid != cid
                            and any(
                                ht == q or _norm_url(hu) == q_url or q in ht or q_raw in hu
                                for ht, hu in pairs
                            )
                        }
                        if other_hist_owners:
                            return None, pages
                if cid:
                    self._query_owners.setdefault(q_own_key, set()).add(cid)
                return cand, pages

            # 1. Exact live tab ID (or exact 12-char ID prefix as returned by `tabs`).
            for p in pages:
                pid_l = str(p.get("id") or "").lower()
                if pid_l == q or (len(q) == 12 and pid_l.startswith(q)):
                    return _accept_q(p, by_id=True)
            # 2. Closed tab ID fails closed IMMEDIATELY (never matches an unrelated tab's title/URL).
            if q in self._seen_tab_ids:
                return None, pages
            # 2b. Any previously seen exact title or exact URL whose owner closed OR navigated away
            #     fails closed BEFORE matching another tab that later adopted that title or URL!
            exact_live_u = [p for p in pages if _norm_url(str(p.get("url") or "")) == q_url]
            exact_live_u_ids = {str(p.get("id") or "") for p in exact_live_u}
            exact_live_t = [p for p in pages if str(p.get("title") or "").strip().lower() == q]
            exact_live_t_ids = {str(p.get("id") or "") for p in exact_live_t}
            seen_exact_title_owners = self._seen_exact_titles.get(q)
            if seen_exact_title_owners and not seen_exact_title_owners.issubset(exact_live_t_ids):
                return None, pages
            seen_exact_url_owners = self._seen_exact_urls.get(q_url)
            if seen_exact_url_owners and not seen_exact_url_owners.issubset(exact_live_u_ids):
                return None, pages
            # 3. Any previously seen truncated `tabs` URL OR truncated `tabs` title whose owner closed
            #    OR navigated away fails closed BEFORE ANY exact URL/title matching (so a closed/navigated
            #    tab whose truncated 80-char title equals another tab's full URL can NEVER redirect!).
            current_trunc_u = [p for p in pages if len(str(p.get("url") or "")) > 180 and _norm_url(str(p.get("url") or "")[:180]) == q_url]
            current_trunc_u_ids = {str(p.get("id") or "") for p in current_trunc_u}
            trunc_url_owners = self._seen_trunc_urls.get(q_url)
            if trunc_url_owners and not trunc_url_owners.issubset(current_trunc_u_ids):
                return None, pages
            current_trunc_t = [p for p in pages if len(str(p.get("title") or "")) > 80 and str(p.get("title") or "")[:80].strip().lower() == q]
            current_trunc_t_ids = {str(p.get("id") or "") for p in current_trunc_t}
            trunc_title_owners = self._seen_trunc_titles.get(q)
            if trunc_title_owners and not trunc_title_owners.issubset(current_trunc_t_ids):
                return None, pages
            # 4. Exact live tab URL (require UNIQUE match so an unrelated sibling adopting the URL can NEVER hijack!).
            if len(exact_live_u) > 1:
                return None, pages
            if len(exact_live_u) == 1:
                if seen_exact_title_owners and not seen_exact_title_owners.issubset(exact_live_u_ids):
                    return None, pages
                if trunc_url_owners and not trunc_url_owners.issubset(exact_live_u_ids):
                    return None, pages
                if trunc_title_owners and not trunc_title_owners.issubset(exact_live_u_ids):
                    return None, pages
                return _accept_q(exact_live_u[0])
            # 5. Closed/navigated exact URL or live truncated `tabs` URL.
            if q_url in self._seen_exact_urls:
                return None, pages
            if trunc_url_owners:
                if seen_exact_title_owners and not seen_exact_title_owners.issubset(current_trunc_u_ids):
                    return None, pages
                if trunc_title_owners and not trunc_title_owners.issubset(current_trunc_u_ids):
                    return None, pages
                if len(current_trunc_u) == 1:
                    return _accept_q(current_trunc_u[0])
                return None, pages
            # 6. Exact live tab title (require UNIQUE match so an unrelated sibling adopting the title can NEVER hijack!).
            if len(exact_live_t) > 1:
                return None, pages
            if len(exact_live_t) == 1:
                if seen_exact_url_owners and not seen_exact_url_owners.issubset(exact_live_t_ids):
                    return None, pages
                if trunc_title_owners and not trunc_title_owners.issubset(exact_live_t_ids):
                    return None, pages
                if trunc_url_owners and not trunc_url_owners.issubset(exact_live_t_ids):
                    return None, pages
                return _accept_q(exact_live_t[0])
            # 7. Closed/navigated exact title or live truncated `tabs` title.
            if q in self._seen_exact_titles:
                return None, pages
            if trunc_title_owners:
                if seen_exact_url_owners and not seen_exact_url_owners.issubset(current_trunc_t_ids):
                    return None, pages
                if trunc_url_owners and not trunc_url_owners.issubset(current_trunc_t_ids):
                    return None, pages
                if len(current_trunc_t) == 1:
                    return _accept_q(current_trunc_t[0])
                return None, pages
            pref_id = [p for p in pages if str(p.get("id") or "").lower().startswith(q)]
            if len(pref_id) == 1:
                return _accept_q(pref_id[0], by_id=True)
            if len(pref_id) > 1:
                return None, pages
            sub_live = [
                p for p in pages
                if q in str(p.get("title") or "").lower() or q_raw in str(p.get("url") or "")
            ]
            if len(sub_live) == 1:
                sub_live_id = str(sub_live[0].get("id") or "")
                hist_owners = {
                    tid
                    for tid, pairs in self._tab_history.items()
                    if any(q in ht or q_raw in hu for ht, hu in pairs)
                }
                if hist_owners and not hist_owners.issubset({sub_live_id}):
                    return None, pages
                return _accept_q(sub_live[0])
            return None, pages
        return pages[0], pages

    async def run(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        before_dispatch: Callable[[], Awaitable[bool]] | None = None,
        is_aborted: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Execute one browser action (`tabs`, `goto`, `snapshot`, `click`, `fill`, `eval`)."""
        p = params or {}
        act = (action or "").strip().lower()
        if "tab" in p:
            raw_tab = p["tab"]
            if not isinstance(raw_tab, str) or not raw_tab.strip():
                return {"ok": False, "error": f"invalid tab target: {raw_tab!r}"}
            tab_q = raw_tab.strip()
        else:
            tab_q = ""
        if "ref" in p and act in ("click", "fill"):
            raw_ref = p["ref"]
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                return {"ok": False, "error": f"invalid DOM ref: {raw_ref!r}"}
            ref = raw_ref.strip()
        else:
            ref = str(p.get("ref") or "").strip() if isinstance(p.get("ref"), str) else ""
        prev_tab_urls_snap = {k: str(v[1] or "") for k, v in self._tab_info.items()}
        page, pages = await self._pick_page(tab_q, allow_url_update=(act in ("tabs", "snapshot", "goto")))

        # When `/json/list` discovery itself failed (e.g. connection reset), preserve any unambiguous
        # previously known tab identity (preferring a ref's bound originating tab over default tab A!)
        # so identical same-tab retries cleanly recover once DevTools returns!
        if page is None and not self._last_discovery_ok and act != "tabs":
            if ref and act in ("click", "fill") and not tab_q and ref in self._ref_page_map:
                known_tid = self._ref_page_map[ref]
                known_turl = str(
                    (self._ref_meta.get(ref) or {}).get("tab_url")
                    or (self._tab_info.get(known_tid) or ("", ""))[1]
                    or ""
                )
            else:
                known_tid, known_turl = self._lookup_known_tab(tab_q)
            err_msg = (
                f"tab not found: {tab_q!r} (browser DevTools endpoint unavailable)"
                if tab_q
                else "no browser DevTools endpoint active; use visual [id]/coordinates or open_url"
            )
            return {
                "ok": False,
                "error": err_msg,
                "discovery_failed": True,
                "tab_id": known_tid,
                "tab_url": known_turl,
            }

        # An explicitly requested tab that was not found MUST ALWAYS fail immediately —
        # NEVER ignore a missing explicit `tab` even when `ref` is bound or 0 pages exist!
        if tab_q and page is None:
            return {"ok": False, "error": f"tab not found: {tab_q!r}"}

        # Bind DOM refs strictly to their originating tab ID; unknown/stale refs fail closed
        # rather than falling back to a `selector` inside a different tab!
        # Preserve case-sensitive paths/queries/fragments for BOTH full URLs AND path-only queries (e.g. `/order` vs `/Order`).
        if has_url_scheme(tab_q):
            tab_q_key = _norm_url(tab_q)
        elif "/" in tab_q or "?" in tab_q or "#" in tab_q:
            tab_q_key = tab_q
        else:
            tab_q_key = tab_q.lower()
        if ref and act in ("click", "fill"):
            if ref not in self._ref_page_map:
                return {"ok": False, "error": f"unknown or stale DOM ref: {ref!r}", "tab_id": str((page or {}).get("id") or ""), "tab_url": str((page or {}).get("url") or "")}
            bound_id = self._ref_page_map[ref]
            bound_page = next((pg for pg in pages if str(pg.get("id") or "") == bound_id), None)
            if bound_page is None:
                return {"ok": False, "error": f"originating tab for ref {ref!r} is no longer open", "tab_id": bound_id, "tab_url": str((self._ref_meta.get(ref) or {}).get("tab_url") or "")}
            if tab_q and (ref, tab_q_key) in self._rejected_ref_tabs:
                return {"ok": False, "error": f"ref {ref!r} belongs to another tab, not {tab_q!r}", "tab_id": str((page or {}).get("id") or ""), "tab_url": str((page or {}).get("url") or ""), "ref_tab_id": bound_id}
            if tab_q and page is not None and str(page.get("id") or "") != bound_id:
                self._rejected_ref_tabs.add((ref, tab_q_key))
                return {"ok": False, "error": f"ref {ref!r} belongs to another tab, not {tab_q!r}", "tab_id": str(page.get("id") or ""), "tab_url": str(page.get("url") or ""), "ref_tab_id": bound_id}
            page = bound_page

        async def _guard_ok() -> bool:
            if is_aborted is not None and is_aborted():
                return False
            if before_dispatch is None:
                return True
            if not await before_dispatch():
                return False
            return not (is_aborted is not None and is_aborted())

        if act == "tabs":
            if pages:
                return {
                    "ok": True,
                    "mode": "cdp",
                    "tabs": [
                        {"id": str(t.get("id") or "")[:12], "title": str(t.get("title") or "")[:80], "url": str(t.get("url") or "")[:180]}
                        for t in pages[:25]
                    ],
                }
            return {"ok": False, "error": "no browser DevTools endpoint active; use open_url or visual actions"}

        if act == "goto":
            url = str(p.get("url") or "").strip()
            if not url:
                return {"ok": False, "error": "missing url"}
            if not has_url_scheme(url):
                url = "https://" + url
            if not page:
                return {"ok": False, "error": "no browser DevTools endpoint active; use open_url"}
            try:
                nav = await self._cdp_call(
                    page["webSocketDebuggerUrl"],
                    "Page.navigate",
                    {"url": url},
                    before_send=_guard_ok,
                )
                if isinstance(nav, dict) and nav.get("errorText"):
                    return {"ok": False, "error": f"navigation failed: {nav['errorText']}", "tab_id": str(page.get("id") or "")}
                await asyncio.sleep(0.45)
                gt_pid = str(page.get("id") or "")
                if gt_pid:
                    prev_t_gt, _ = self._tab_info.get(gt_pid, ("", ""))
                    self._tab_info[gt_pid] = (prev_t_gt, url)
                    self._record_seen_tab(gt_pid, url=url)
                return {"ok": True, "mode": "cdp", "url": url, "tab_id": gt_pid}
            except InterruptedError:
                return {"ok": False, "error": "aborted", "tab_id": str(page.get("id") or "")}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": f"CDP error: {exc}", "tab_id": str(page.get("id") or "")}

        if not page:
            return {"ok": False, "error": "no browser DevTools endpoint active; use visual [id]/coordinates or open_url"}

        ws_url = str(page["webSocketDebuggerUrl"])
        page_id = str(page.get("id") or "")
        prev_known_url = prev_tab_urls_snap.get(page_id, "") if page_id else ""
        live_disc_url = str(page.get("url") or "")
        saved_tab_url = prev_known_url or (str((self._tab_info.get(page_id) or ("", ""))[1] or "") if page_id else "")
        page_url = live_disc_url or saved_tab_url
        ref_orig_url_init = str((self._ref_meta.get(ref) or {}).get("tab_url") or "") if ref else ""
        origin_page_url = ref_orig_url_init or prev_known_url or page_url
        live_page_url = origin_page_url
        confirmed_live_url = ref_orig_url_init
        # Always pin dispatch verification to the requested URL (when supplied, even alongside `tab`
        # or `ref`!) or the last observed/discovered tab URL so navigating `/live -> /dest` before or during
        # the dispatch gate fails closed for ALL click, fill, and eval calls!
        raw_req_url = str(p.get("url") or "").strip() if isinstance(p.get("url"), str) else ""
        req_url_norm = _norm_url(raw_req_url) if has_url_scheme(raw_req_url) else ""
        if act in ("click", "fill", "eval") and req_url_norm:
            check_cur_u = live_disc_url or origin_page_url
            if check_cur_u and _norm_url(check_cur_u) != req_url_norm:
                return {
                    "ok": False,
                    "error": "tab URL does not match requested URL before dispatch",
                    "tab_id": page_id,
                    "tab_url": req_url_norm,
                }
            exp_tab_url = req_url_norm
            origin_page_url = req_url_norm
            live_page_url = req_url_norm
        elif act in ("click", "fill", "eval") and prev_known_url and live_disc_url and _norm_url(live_disc_url) != _norm_url(prev_known_url):
            return {
                "ok": False,
                "error": "tab navigated away from last observed URL before dispatch",
                "tab_id": page_id,
                "tab_url": prev_known_url,
            }
        elif origin_page_url:
            exp_tab_url = _norm_url(origin_page_url)
        elif has_url_scheme(tab_q):
            exp_tab_url = _norm_url(tab_q)
        else:
            exp_tab_url = ""
        # If rediscovery returned an empty URL for a cold tab with no cached URL, probe live
        # `location.href` BEFORE running `before_dispatch` and FAIL CLOSED if the probe fails!
        if act in ("click", "fill", "eval") and not exp_tab_url and before_dispatch is not None:
            try:
                pre_u = await self._cdp_eval(ws_url, "String((typeof location !== 'undefined' && location && location.href) || '')")
            except Exception as exc_pu:
                return {
                    "ok": False,
                    "error": f"cannot verify current tab URL before dispatch: {exc_pu}",
                    "tab_id": page_id,
                    "tab_url": "",
                }
            if not isinstance(pre_u, str) or not pre_u.strip():
                return {
                    "ok": False,
                    "error": "cannot verify current tab URL before dispatch (empty location.href)",
                    "tab_id": page_id,
                    "tab_url": "",
                }
            exp_tab_url = _norm_url(pre_u)
            origin_page_url = pre_u
            live_page_url = pre_u
            if page_id:
                prev_t_pu, _ = self._tab_info.get(page_id, ("", ""))
                self._tab_info[page_id] = (prev_t_pu, pre_u)
        exp_tab_trunc = False
        try:
            if act == "snapshot":
                self._snap_seq += 1
                snap_seq = self._snap_seq
                prefix = f"t{snap_seq}_"
                data = await self._cdp_eval(ws_url, _build_dom_snapshot_js(prefix))
                live_url = str((data or {}).get("url") or page_url) if isinstance(data, dict) else page_url
                live_page_url = live_url
                if isinstance(data, dict) and page_id:
                    tab_title = str(data.get("title") or page.get("title") or "")
                    tab_url = live_url
                    self._tab_info[page_id] = (tab_title, tab_url)
                    self._record_seen_tab(page_id, title=tab_title, url=tab_url)
                    self._ref_page_map = {k: v for k, v in self._ref_page_map.items() if v != page_id}
                    snap_items = [it for it in (data.get("items") or []) if isinstance(it, dict) and it.get("ref")]
                    rn_counts: dict[tuple[str, str], int] = {}
                    struct_counts: dict[tuple[str, str, str, str, str, str], int] = {}
                    for it in snap_items:
                        rn_k = (str(it.get("role") or ""), str(it.get("name") or ""))
                        rn_counts[rn_k] = rn_counts.get(rn_k, 0) + 1
                        st_k = (
                            rn_k[0],
                            rn_k[1],
                            str(it.get("dom_id") or ""),
                            str(it.get("form_id") or ""),
                            str(it.get("row_ctx") or ""),
                            str(it.get("data_sig") or ""),
                        )
                        struct_counts[st_k] = struct_counts.get(st_k, 0) + 1
                    for it in snap_items:
                        rkey = str(it["ref"])
                        role_s = str(it.get("role") or "")
                        name_s = str(it.get("name") or "")
                        dom_id_s = str(it.get("dom_id") or "")
                        form_id_s = str(it.get("form_id") or "")
                        row_ctx_s = str(it.get("row_ctx") or "")
                        data_sig_s = str(it.get("data_sig") or "")
                        idx_part = rkey.split("_", 1)[1] if "_" in rkey else rkey
                        has_struct_id = (
                            bool(it["has_identity"])
                            if "has_identity" in it
                            else bool(dom_id_s or form_id_s or row_ctx_s)
                        )
                        st_k = (role_s, name_s, dom_id_s, form_id_s, row_ctx_s, data_sig_s)
                        eff_rn_cnt = max(rn_counts.get((role_s, name_s), 0), int(it.get("doc_rn_count") or 0))
                        eff_st_cnt = max(struct_counts.get(st_k, 0), int(it.get("doc_struct_count") or 0))
                        is_unique_by_name = bool(name_s) and eff_rn_cnt == 1
                        is_unique_by_struct = has_struct_id and eff_st_cnt == 1
                        self._ref_page_map[rkey] = page_id
                        self._ref_meta[rkey] = {
                            "tab_id": page_id,
                            "tab_title": tab_title,
                            "tab_url": tab_url,
                            "snap_seq": snap_seq,
                            "role": role_s,
                            "name": name_s,
                            "idx": idx_part,
                            "doc_id": str(it.get("doc_id") or ""),
                            "node_id": str(it.get("node_id") or ""),
                            "dom_id": dom_id_s,
                            "form_id": form_id_s,
                            "row_ctx": row_ctx_s,
                            "data_sig": data_sig_s,
                            "has_identity": has_struct_id,
                            "ambiguous_name": not (is_unique_by_name or is_unique_by_struct),
                        }
                return {"ok": True, "mode": "cdp", "snapshot": data, "tab_id": page_id, "tab_url": live_url}
            if act == "eval":
                expr = str(p.get("js") or p.get("expr") or p.get("code") or "").strip()
                if not expr:
                    return {"ok": False, "error": "missing js expression", "tab_id": page_id, "tab_url": live_page_url}
                wrapped = (
                    "(async () => {"
                    "  const __normUrl = (u) => { const r = String(u || '').trim(); const cl = r.indexOf(':'); if (cl > 0) { const sc = r.slice(0, cl); const c0 = sc.charCodeAt(0); let ok = (c0 >= 65 && c0 <= 90) || (c0 >= 97 && c0 <= 122); for (let i = 1; ok && i < sc.length; i += 1) { const cc = sc.charCodeAt(i); if (!((cc >= 65 && cc <= 90) || (cc >= 97 && cc <= 122) || (cc >= 48 && cc <= 57) || sc[i] === '+' || sc[i] === '-' || sc[i] === '.')) ok = false; } if (ok) { if (r.slice(cl, cl + 3) === '://') { const rest = r.slice(cl + 3); let cut = rest.length; for (let i = 0; i < rest.length; i += 1) { const c = rest[i]; if (c === '/' || c === '?' || c === '#') { cut = i; break; } } const auth = rest.slice(0, cut); const atIdx = auth.lastIndexOf('@'); const authNorm = atIdx >= 0 ? (auth.slice(0, atIdx + 1) + auth.slice(atIdx + 1).toLowerCase()) : auth.toLowerCase(); return sc.toLowerCase() + '://' + authNorm + rest.slice(cut); } return sc.toLowerCase() + r.slice(cl); } } return r; };"
                    f"  const __expUrl = {json.dumps(exp_tab_url)}; const __expTrunc = {json.dumps(exp_tab_trunc)}; const __origUrl = {json.dumps(origin_page_url)};"
                    "  const __u = String((typeof location !== 'undefined' && location && location.href) || '');"
                    "  if (__expUrl) {"
                    "    const __nu = __u ? __normUrl(__u) : '';"
                    "    const __okU = Boolean(__nu) && (__nu === __expUrl || (__expTrunc && __u.length > 180 && __normUrl(__u.slice(0, 180)) === __expUrl));"
                    "    if (!__okU) return {__glide_eval: 1, ok: false, error: 'tab navigated away from requested URL before dispatch', page_url: __origUrl || __expUrl};"
                    "  }"
                    f"  try {{ const __v = await eval({json.dumps(expr)}); return {{__glide_eval: 1, ok: true, value: __v, page_url: __u}}; }}"
                    "  catch (__e) { return {__glide_eval: 1, ok: false, error: (__e && __e.name ? __e.name + ': ' + __e.message : String(__e)), page_url: __u}; }"
                    "})()"
                )
                val = await self._cdp_eval(ws_url, wrapped, before_send=_guard_ok)
                if isinstance(val, dict) and val.get("__glide_eval") == 1:
                    ev_url = str(val.get("page_url") or live_page_url)
                    if val.get("page_url"):
                        confirmed_live_url = ev_url
                        origin_page_url = ev_url
                        self._record_seen_tab(page_id, url=ev_url)
                        if page_id and not prev_known_url:
                            prev_t_ev, _ = self._tab_info.get(page_id, ("", ""))
                            self._tab_info[page_id] = (prev_t_ev, ev_url)
                    live_page_url = ev_url
                    if not val.get("ok"):
                        return {"ok": False, "error": f"CDP error: {val.get('error') or 'JS error'}", "tab_id": page_id, "tab_url": ev_url}
                    return {"ok": True, "mode": "cdp", "value": val.get("value"), "tab_id": page_id, "tab_url": ev_url}
                return {"ok": True, "mode": "cdp", "value": val, "tab_id": page_id, "tab_url": live_page_url}
            if act == "click":
                selector = str(p.get("selector") or "").strip()
                text_match = str(p.get("text") or "").strip()
                lookup = (
                    f"(() => {{"
                    f"{_JS_SIG_HELPERS}"
                    f"const startUrl = String((typeof location !== 'undefined' && location && location.href) || '');"
                    f"const expTabUrl = {json.dumps(exp_tab_url)}; const expTabTrunc = {json.dumps(exp_tab_trunc)}; const origTabUrl = {json.dumps(origin_page_url)};"
                    f"if (expTabUrl && startUrl) {{"
                    f"  const nu = normUrl(startUrl);"
                    f"  const okU = nu === expTabUrl || (expTabTrunc && startUrl.length > 180 && normUrl(startUrl.slice(0, 180)) === expTabUrl);"
                    f"  if (!okU) return {{ok: false, error: 'tab navigated away from requested URL before dispatch', page_url: origTabUrl || expTabUrl}};"
                    f"}}"
                    f"try {{"
                    f"let el = null;"
                    f"const ref = {json.dumps(ref)}; const sel = {json.dumps(selector)}; const txt = {json.dumps(text_match)}.toLowerCase();"
                    f"const pageUrl = startUrl;"
                    f"if (ref) {{"
                    f"  el = (window.__glideRefs && window.__glideRefs[ref]) || null;"
                    f"  if (!el || !el.isConnected) return {{ok: false, error: 'target DOM ref not found or detached', page_url: pageUrl}};"
                    f"  const savedUrl = window.__glideRefUrls && window.__glideRefUrls[ref];"
                    f"  if (typeof savedUrl === 'string' && savedUrl && pageUrl !== savedUrl) return {{ok: false, error: 'page URL changed since snapshot; re-snapshot first', page_url: savedUrl}};"
                    f"  const savedSig = window.__glideRefSigs && window.__glideRefSigs[ref];"
                    f"  if (typeof savedSig === 'string' && nodeMeta(el, null, false).sig !== savedSig) return {{ok: false, error: 'target DOM ref changed or recycled since snapshot; re-snapshot first', page_url: pageUrl}};"
                    f"}} else {{"
                    f"  if (sel) el = document.querySelector(sel);"
                    f"  if (!el && txt) {{"
                    f"    let exactEl = null; let subEl = null;"
                    f"    for (const cand of document.querySelectorAll('a,button,[role=button],[role=tab],[role=menuitem],input[type=submit]')) {{"
                    f"      const st = window.getComputedStyle(cand);"
                    f"      if (!st || st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) continue;"
                    f"      const cr = cand.getBoundingClientRect();"
                    f"      if (cr.width < 2 || cr.height < 2) continue;"
                    f"      const s = normWs(cand.innerText || cand.getAttribute('aria-label') || cand.value || '').toLowerCase();"
                    f"      if (!s) continue;"
                    f"      if (s === txt && !exactEl) {{ exactEl = cand; break; }}"
                    f"      if (!subEl && s.includes(txt)) {{ subEl = cand; }}"
                    f"    }}"
                    f"    el = exactEl || subEl;"
                    f"  }}"
                    f"}}"
                    f"if (!el || !el.isConnected) return {{ok: false, error: 'target DOM element not found or detached', page_url: pageUrl}};"
                    f"if (isDisabled(el)) return {{ok: false, error: 'target DOM element is disabled', page_url: pageUrl}};"
                    f"const preScrollMeta = nodeMeta(el, null, false);"
                    f"const preScrollUrl = String(location.href || '');"
                    f"el.scrollIntoView({{block:'center', inline:'center'}});"
                    f"if (!el.isConnected) return {{ok: false, error: 'target DOM element detached during scroll', page_url: preScrollUrl}};"
                    f"if (isDisabled(el)) return {{ok: false, error: 'target DOM element became disabled during scroll', page_url: preScrollUrl}};"
                    f"if (preScrollUrl && String(location.href || '') !== preScrollUrl) return {{ok: false, error: 'page URL changed during scroll; re-snapshot first', page_url: preScrollUrl}};"
                    f"if (nodeMeta(el, null, false).sig !== preScrollMeta.sig) return {{ok: false, error: 'target DOM changed during scroll; re-snapshot first', page_url: preScrollUrl}};"
                    f"const r = el.getBoundingClientRect();"
                    f"if (r.width < 2 || r.height < 2) return {{ok: false, error: 'target DOM element is hidden or zero-sized', page_url: preScrollUrl}};"
                    f"window.__glideLastClickEl = el;"
                    f"window.__glideLastClickMeta = {{el, sig: preScrollMeta.sig, url: preScrollUrl}};"
                    f"return {{ok: true, page_url: preScrollUrl, x: Math.round(r.left + r.width/2), y: Math.round(r.top + r.height/2), label: (el.innerText || el.getAttribute('aria-label') || el.tagName).slice(0,50)}};"
                    f"}} catch (__err) {{"
                    f"  return {{ok: false, error: 'JS error: ' + (__err && __err.message ? __err.message : String(__err)), page_url: startUrl || String((typeof location !== 'undefined' && location && location.href) || '')}};"
                    f"}}"
                    f"}})()"
                )
                def _build_recheck_js(expected_url: str) -> str:
                    return (
                        "(() => {"
                        + _JS_SIG_HELPERS
                        + f"const origUrl = {json.dumps(expected_url)};"
                        "const meta = window.__glideLastClickMeta;"
                        "const el = (meta && meta.el) || window.__glideLastClickEl;"
                        "const curUrl = String(location.href || '');"
                        "if (!meta || !el || !el.isConnected) return {ok: false, error: 'target detached or navigated after hover', page_url: origUrl};"
                        "if (isDisabled(el)) return {ok: false, error: 'target became disabled during hover', page_url: origUrl};"
                        "if (origUrl && curUrl !== origUrl) return {ok: false, error: 'page URL changed during hover; re-snapshot first', page_url: origUrl};"
                        "if (typeof meta.sig === 'string' && nodeMeta(el, null, false).sig !== meta.sig) return {ok: false, error: 'target DOM changed during hover; re-snapshot first', page_url: origUrl};"
                        "const r = el.getBoundingClientRect();"
                        "if (r.width < 2 || r.height < 2) return {ok: false, error: 'target hidden after hover', page_url: origUrl};"
                        "const cx = Math.round(r.left + r.width/2); const cy = Math.round(r.top + r.height/2);"
                        "if (typeof document.elementFromPoint === 'function') {"
                        "  const topEl = document.elementFromPoint(cx, cy);"
                        "  if (!topEl || (topEl !== el && !el.contains(topEl))) {"
                        "    return {ok: false, error: 'target obscured or pointer-inert after hover', page_url: origUrl};"
                        "  }"
                        "}"
                        "if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {"
                        "  if (typeof window.__glideClearClickGuard === 'function') { try { window.__glideClearClickGuard(); } catch (_) {} }"
                        "  window.__glideClickGuardTripped = '';"
                        "  const _evTypes = ['pointerdown', 'mousedown', 'mouseup', 'click', 'submit'];"
                        "  let _cleaned = false;"
                        "  const _cleanup = () => {"
                        "    if (_cleaned) return;"
                        "    _cleaned = true;"
                        "    for (let i = 0; i < _evTypes.length; i += 1) { try { window.removeEventListener(_evTypes[i], _guardFn, true); } catch (_) {} }"
                        "  };"
                        "  const _guardFn = (ev) => {"
                        "    let err = '';"
                        "    const nowU = String((typeof location !== 'undefined' && location && location.href) || '');"
                        "    if (!el || !el.isConnected) err = 'target detached before mouse event';"
                        "    else if (isDisabled(el)) err = 'target became disabled before mouse event';"
                        "    else if (origUrl && nowU !== origUrl) err = 'page URL changed before mouse event';"
                        "    else if (typeof meta.sig === 'string' && nodeMeta(el, null, false).sig !== meta.sig) err = 'target DOM changed before mouse event';"
                        "    else if (ev && ev.target && ev.type !== 'submit' && ev.target !== el && (!el.contains || !el.contains(ev.target))) err = 'mouse event target drifted from verified element';"
                        "    if (err) {"
                        "      window.__glideClickGuardTripped = err;"
                        "      if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();"
                        "      if (ev && typeof ev.stopImmediatePropagation === 'function') ev.stopImmediatePropagation();"
                        "    }"
                        "    if (ev && ev.type === 'click') _cleanup();"
                        "  };"
                        "  for (let i = 0; i < _evTypes.length; i += 1) window.addEventListener(_evTypes[i], _guardFn, true);"
                        "  window.__glideClearClickGuard = _cleanup;"
                        "  if (typeof setTimeout === 'function') setTimeout(_cleanup, 1500);"
                        "}"
                        "return {ok: true, x: cx, y: cy, page_url: origUrl};"
                        "})()"
                    )
                # Execute lookup -> hover -> post-hover geometry/identity recheck -> mousePressed/mouseReleased
                # atomically on ONE single WebSocket session (zero second-connection movement gap!).
                async with self._open_ws(ws_url) as ws:
                    seq = 0
                    pending_rel: tuple[str, dict[str, Any]] | None = None
                    nav_aborted_c: str | None = None
                    armed_nav_c = True
                    exp_nav_c = exp_tab_url
                    loop = asyncio.get_running_loop()

                    async def _req(
                        method: str,
                        params: dict[str, Any],
                        *,
                        release_on_send: tuple[str, dict[str, Any]] | None = None,
                        is_release_send: bool = False,
                    ) -> dict[str, Any]:
                        nonlocal seq, pending_rel, nav_aborted_c
                        seq += 1
                        my_id = seq
                        payload = json.dumps({"id": my_id, "method": method, "params": params})
                        if is_release_send:
                            pending_rel = None
                            send_task = asyncio.ensure_future(ws.send(payload))
                            try:
                                await asyncio.shield(send_task)
                            except asyncio.CancelledError:
                                try:
                                    await asyncio.wait_for(send_task, timeout=0.5)
                                except Exception:
                                    pass
                                raise
                        else:
                            # Arm release BEFORE `await ws.send(...)` so cancellation during send drain releases cleanly!
                            if release_on_send is not None:
                                pending_rel = release_on_send
                            await ws.send(payload)
                        deadline = loop.time() + 4.0
                        while True:
                            rem = deadline - loop.time()
                            if rem <= 0:
                                raise TimeoutError(f"CDP {method} timed out")
                            raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                            msg = json.loads(raw)
                            if armed_nav_c and "id" not in msg and isinstance(msg.get("method"), str):
                                ev_m = msg["method"]
                                ev_p = msg.get("params") or {}
                                if ev_m == "Page.frameNavigated":
                                    fr = ev_p.get("frame") or {}
                                    if not fr.get("parentId"):
                                        fu = str(fr.get("url") or "")
                                        if not exp_nav_c or (fu and _norm_url(fu) != exp_nav_c):
                                            nav_aborted_c = "page navigated away before mouse press"
                                elif ev_m == "Page.navigatedWithinDocument":
                                    nu_ev = str(ev_p.get("url") or "")
                                    if not exp_nav_c or (nu_ev and _norm_url(nu_ev) != exp_nav_c):
                                        nav_aborted_c = "page navigated away before mouse press"
                                elif ev_m == "Target.targetInfoChanged":
                                    ti_ev = ev_p.get("targetInfo") or {}
                                    ti_id = str(ti_ev.get("targetId") or "")
                                    ti_u = str(ti_ev.get("url") or "")
                                    if (not ti_id or ti_id == page_id) and ti_u and exp_nav_c and _norm_url(ti_u) != exp_nav_c:
                                        nav_aborted_c = "target URL changed before mouse press"
                                elif ev_m in (
                                    "Page.frameStartedNavigating",
                                    "Page.frameStartedLoading",
                                    "Page.frameRequestedNavigation",
                                    "Runtime.executionContextDestroyed",
                                    "Runtime.executionContextsCleared",
                                ):
                                    nav_aborted_c = f"page navigation event ({ev_m}) before mouse press"
                            if msg.get("id") == my_id:
                                if msg.get("error"):
                                    raise RuntimeError(str(msg["error"].get("message") or msg["error"]))
                                return msg.get("result") or {}

                    async def _eval(expr_js: str) -> Any:
                        res = await _req("Runtime.evaluate", {"expression": expr_js, "returnByValue": True, "awaitPromise": True})
                        if res.get("exceptionDetails"):
                            exc = res["exceptionDetails"].get("exception") or {}
                            raise RuntimeError(str(exc.get("description") or res["exceptionDetails"].get("text") or "JS error"))
                        return (res.get("result") or {}).get("value")

                    try:
                        if not await _guard_ok():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": live_page_url}
                        hit = await _eval(lookup)
                        ref_orig_url = str((self._ref_meta.get(ref) or {}).get("tab_url") or "") if ref else ""
                        hit_page_url = str((hit or {}).get("page_url") or "") if isinstance(hit, dict) else ""
                        if hit_page_url:
                            confirmed_live_url = hit_page_url
                            self._record_seen_tab(page_id, url=hit_page_url)
                            if page_id and not prev_known_url:
                                prev_t_hc, _ = self._tab_info.get(page_id, ("", ""))
                                self._tab_info[page_id] = (prev_t_hc, hit_page_url)
                        click_url = hit_page_url or origin_page_url
                        if click_url and not exp_nav_c:
                            exp_nav_c = _norm_url(click_url)
                        if not isinstance(hit, dict) or not hit.get("ok"):
                            fail_url = ref_orig_url or hit_page_url or origin_page_url
                            return {"ok": False, "error": str((hit or {}).get("error") or "target DOM element not found"), "tab_id": page_id, "tab_url": fail_url}
                        if nav_aborted_c:
                            return {"ok": False, "error": nav_aborted_c, "tab_id": page_id, "tab_url": click_url}
                        origin_page_url = ref_orig_url or click_url
                        live_page_url = origin_page_url
                        x, y = int(hit["x"]), int(hit["y"])
                        if not await _guard_ok():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": click_url}
                        await _req("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
                        if nav_aborted_c:
                            return {"ok": False, "error": nav_aborted_c, "tab_id": page_id, "tab_url": click_url}
                        if not await _guard_ok():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": click_url}
                        # Verify live tab-list state BEFORE final DOM/URL recheck (fail CLOSED on empty/error/mismatch!)
                        # so no async yield separates final DOM/URL verification from `mousePressed`!
                        if click_url and page_id:
                            try:
                                try:
                                    base_chk_c, live_chk_c = await self._discover_pages(update_cache=False)
                                except TypeError:
                                    base_chk_c, live_chk_c = await self._discover_pages()
                            except Exception as exc_dc:
                                return {"ok": False, "error": f"tab discovery failed before mouse press: {exc_dc}", "tab_id": page_id, "tab_url": click_url}
                            if not live_chk_c:
                                return {"ok": False, "error": "tab discovery returned empty list before mouse press", "tab_id": page_id, "tab_url": click_url}
                            lpg_c = next((pg for pg in live_chk_c if str(pg.get("id") or "") == page_id), None)
                            if lpg_c is None:
                                return {"ok": False, "error": "target tab closed before mouse press", "tab_id": page_id, "tab_url": click_url}
                            lu_c = str(lpg_c.get("url") or "")
                            if (live_disc_url and not lu_c) or (lu_c and _norm_url(lu_c) != _norm_url(click_url)):
                                return {"ok": False, "error": "tab navigated away before mouse press", "tab_id": page_id, "tab_url": click_url}
                        if nav_aborted_c:
                            return {"ok": False, "error": nav_aborted_c, "tab_id": page_id, "tab_url": click_url}
                        after_hover = await _eval(_build_recheck_js(click_url))
                        if nav_aborted_c:
                            return {"ok": False, "error": nav_aborted_c, "tab_id": page_id, "tab_url": click_url}
                        if not isinstance(after_hover, dict) or not after_hover.get("ok"):
                            return {"ok": False, "error": str((after_hover or {}).get("error") or "target moved or detached after hover"), "tab_id": page_id, "tab_url": click_url}
                        x2, y2 = int(after_hover["x"]), int(after_hover["y"])
                        if abs(x2 - x) > 4 or abs(y2 - y) > 4:
                            return {"ok": False, "error": f"target moved during hover ({x},{y} -> {x2},{y2}); re-snapshot before clicking", "tab_id": page_id, "tab_url": click_url}
                        # Synchronous zero-yield abort check immediately before mousePressed so neither
                        # target movement during gate wait nor late abort during recheck can misdirect!
                        if is_aborted is not None and is_aborted():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": click_url}
                        armed_nav_c = False
                        press_p = {"type": "mousePressed", "x": x2, "y": y2, "button": "left", "clickCount": 1}
                        rel_p = {"type": "mouseReleased", "x": x2, "y": y2, "button": "left", "clickCount": 1}
                        await _req("Input.dispatchMouseEvent", press_p, release_on_send=("Input.dispatchMouseEvent", rel_p))
                        await _req("Input.dispatchMouseEvent", rel_p, is_release_send=True)
                        try:
                            cg_res = await asyncio.wait_for(
                                _req(
                                    "Runtime.evaluate",
                                    {
                                        "expression": "(() => { const t = String(window.__glideClickGuardTripped || ''); if (typeof window.__glideClearClickGuard === 'function') { try { window.__glideClearClickGuard(); } catch (_) {} } window.__glideClickGuardTripped = ''; return t; })()",
                                        "returnByValue": True,
                                    },
                                ),
                                timeout=0.25,
                            )
                            cg_tripped = str(((cg_res.get("result") or {}).get("value")) or "")
                            if cg_tripped:
                                return {"ok": False, "error": cg_tripped, "tab_id": page_id, "tab_url": click_url}
                        except Exception:
                            pass
                        return {"ok": True, "mode": "cdp", "tab_id": page_id, "tab_url": click_url, "clicked": {"x": x2, "y": y2, "label": hit.get("label", "")}}
                    except Exception:
                        # NEVER query post-exception `location.href` after a CDP protocol/internal error:
                        # navigation during evaluation would report the destination URL instead of the source!
                        raise
                    finally:
                        if pending_rel is not None:
                            rm, rp = pending_rel
                            pending_rel = None
                            try:
                                seq += 1
                                await asyncio.shield(
                                    asyncio.wait_for(
                                        ws.send(json.dumps({"id": seq, "method": rm, "params": rp})),
                                        timeout=0.5,
                                    )
                                )
                            except Exception:
                                pass
            if act == "fill":
                raw_fill_val = (
                    p["text"]
                    if ("text" in p and p.get("text") is not None)
                    else (p["value"] if ("value" in p and p.get("value") is not None) else None)
                )
                if not isinstance(raw_fill_val, str):
                    return {"ok": False, "error": "missing or non-string required 'text' or 'value' field for browser fill", "tab_id": page_id, "tab_url": live_page_url}
                selector = str(p.get("selector") or "").strip()
                val = raw_fill_val
                enter = _strict_bool(p.get("enter"), False)
                # Strictly reject readOnly/disabled/non-text inputs AND target/URL mutations BOTH
                # before AND after focus (catches focus handlers that swap rows, navigate, or lock input!),
                # settle micro/macrotasks, and verify connection, editability, focus ownership, and readback!
                js_fill = (
                    f"(async () => {{"
                    f"{_JS_SIG_HELPERS}"
                    f"const startUrl = String((typeof location !== 'undefined' && location && location.href) || '');"
                    f"const expTabUrl = {json.dumps(exp_tab_url)}; const expTabTrunc = {json.dumps(exp_tab_trunc)}; const origTabUrl = {json.dumps(origin_page_url)};"
                    f"if (expTabUrl && startUrl) {{"
                    f"  const nu = normUrl(startUrl);"
                    f"  const okU = nu === expTabUrl || (expTabTrunc && startUrl.length > 180 && normUrl(startUrl.slice(0, 180)) === expTabUrl);"
                    f"  if (!okU) return {{ok: false, error: 'tab navigated away from requested URL before dispatch', page_url: origTabUrl || expTabUrl}};"
                    f"}}"
                    f"try {{"
                    f"let el = null;"
                    f"const pageUrl = startUrl;"
                    f"const ref = {json.dumps(ref)}; const sel = {json.dumps(selector)}; const want = {json.dumps(val)};"
                    f"const nonTextTypes = ['button','submit','reset','checkbox','radio','file','image','hidden','range','color'];"
                    f"const checkEditable = (node) => {{"
                    f"  if (!node || !node.isConnected) return 'element not found or detached';"
                    f"  const t = (node.tagName || '').toLowerCase();"
                    f"  if (isDisabled(node) || node.readOnly || String((node.getAttribute && node.getAttribute('aria-readonly')) || '').trim().toLowerCase() === 'true') return 'element is disabled or read-only';"
                    f"  if (t === 'input' && nonTextTypes.includes(String(node.type || 'text').toLowerCase())) return 'input type is not text-editable';"
                    f"  if (!(t === 'input' || t === 'textarea' || node.isContentEditable)) return 'element is not text-editable';"
                    f"  return null;"
                    f"}};"
                    f"if (ref) {{"
                    f"  el = (window.__glideRefs && window.__glideRefs[ref]) || null;"
                    f"  if (!el || !el.isConnected) return {{ok: false, error: 'DOM ref not found or detached', page_url: pageUrl}};"
                    f"  const savedUrl = window.__glideRefUrls && window.__glideRefUrls[ref];"
                    f"  if (typeof savedUrl === 'string' && savedUrl && pageUrl !== savedUrl) return {{ok: false, error: 'page URL changed since snapshot; re-snapshot first', page_url: savedUrl}};"
                    f"  const savedSig = window.__glideRefSigs && window.__glideRefSigs[ref];"
                    f"  if (typeof savedSig === 'string' && nodeMeta(el).sig !== savedSig) return {{ok: false, error: 'DOM ref changed or recycled since snapshot; re-snapshot first', page_url: pageUrl}};"
                    f"}} else if (sel) {{"
                    f"  el = document.querySelector(sel);"
                    f"}}"
                    f"const preErr = checkEditable(el);"
                    f"if (preErr) return {{ok: false, error: preErr, page_url: pageUrl}};"
                    f"const preMeta = nodeMeta(el);"
                    f"const sigBefore = preMeta.sig;"
                    f"const editSigBefore = preMeta.editSig;"
                    f"const urlBefore = String(location.href || '');"
                    f"const r = el.getBoundingClientRect();"
                    f"if (r.width < 2 || r.height < 2) return {{ok: false, error: 'element is hidden or zero-sized', page_url: urlBefore}};"
                    f"el.scrollIntoView({{block:'center'}});"
                    f"if (!el.isConnected) return {{ok: false, error: 'element detached during scroll', page_url: urlBefore}};"
                    f"if (urlBefore && String(location.href || '') !== urlBefore) return {{ok: false, error: 'page URL changed during scroll; re-snapshot first', page_url: urlBefore}};"
                    f"if (nodeMeta(el).sig !== sigBefore) return {{ok: false, error: 'target DOM changed during scroll; re-snapshot first', page_url: urlBefore}};"
                    f"const isOwnedFocus = (node) => {{"
                    f"  const ae = document.activeElement;"
                    f"  return !ae || ae === node;"
                    f"}};"
                    f"el.focus();"
                    f"const afterFocusUrl = String(location.href || '');"
                    f"if (urlBefore && afterFocusUrl !== urlBefore) return {{ok: false, error: 'page URL changed during focus; re-snapshot first', page_url: urlBefore}};"
                    f"const postFocusErr = checkEditable(el);"
                    f"if (postFocusErr) return {{ok: false, error: postFocusErr + ' after focus', page_url: urlBefore}};"
                    f"if (nodeMeta(el).editSig !== editSigBefore) return {{ok: false, error: 'target DOM changed during focus; re-snapshot first', page_url: urlBefore}};"
                    f"if (!isOwnedFocus(el)) {{"
                    f"  return {{ok: false, error: 'element detached or failed to receive focus', page_url: urlBefore}};"
                    f"}}"
                    f"const tag = (el.tagName || '').toLowerCase();"
                    f"if (tag === 'input' || tag === 'textarea') {{"
                    f"  const proto = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value');"
                    f"  if (proto && proto.set) proto.set.call(el, want); else el.value = want;"
                    f"}} else {{"
                    f"  el.textContent = want;"
                    f"}}"
                    f"el.dispatchEvent(new Event('input', {{bubbles: true}}));"
                    f"el.dispatchEvent(new Event('change', {{bubbles: true}}));"
                    f"await Promise.resolve();"
                    f"await new Promise((resolve) => setTimeout(resolve, 0));"
                    f"const afterEditUrl = String(location.href || '');"
                    f"if (urlBefore && afterEditUrl !== urlBefore) return {{ok: false, error: 'page URL changed after input/change handlers', page_url: urlBefore}};"
                    f"const postEditErr = checkEditable(el);"
                    f"if (postEditErr) return {{ok: false, error: postEditErr + ' after input/change handlers', page_url: urlBefore}};"
                    f"if (nodeMeta(el).editSig !== editSigBefore) return {{ok: false, error: 'target DOM changed after input/change handlers; re-snapshot first', page_url: urlBefore}};"
                    f"if (!isOwnedFocus(el)) {{"
                    f"  return {{ok: false, error: 'element lost focus after input/change handlers', page_url: urlBefore}};"
                    f"}}"
                    f"const got = ((tag === 'input' || tag === 'textarea') ? String(el.value) : String(el.textContent || ''));"
                    f"if (got !== want) return {{ok: false, error: 'fill readback mismatch: got ' + got.slice(0, 60), page_url: urlBefore}};"
                    f"window.__glideLastFillEl = el;"
                    f"window.__glideLastFillMeta = {{el, editSig: editSigBefore, url: urlBefore}};"
                    f"return {{ok: true, value: got.slice(0, 80), page_url: urlBefore}};"
                    f"}} catch (__err) {{"
                    f"  return {{ok: false, error: 'JS error: ' + (__err && __err.message ? __err.message : String(__err)), page_url: startUrl || String((typeof location !== 'undefined' && location && location.href) || '')}};"
                    f"}}"
                    f"}})()"
                )
                def _build_verify_focus_js(expected_url: str) -> str:
                    return (
                        f"(() => {{"
                        f"{_JS_SIG_HELPERS}"
                        f"const origUrl = {json.dumps(expected_url)};"
                        f"const meta = window.__glideLastFillMeta;"
                        f"const el = (meta && meta.el) || window.__glideLastFillEl; const want = {json.dumps(val)};"
                        f"const curUrl = String(location.href || '');"
                        f"const nonTextTypes = ['button','submit','reset','checkbox','radio','file','image','hidden','range','color'];"
                        f"if (!meta || !el || !el.isConnected) return {{ok: false, error: 'element detached or navigated before Enter', page_url: origUrl}};"
                        f"if (origUrl && curUrl !== origUrl) return {{ok: false, error: 'page URL changed before Enter', page_url: origUrl}};"
                        f"if (typeof meta.editSig === 'string' && nodeMeta(el).editSig !== meta.editSig) return {{ok: false, error: 'target DOM changed before Enter', page_url: origUrl}};"
                        f"const tag = (el.tagName || '').toLowerCase();"
                        f"if (isDisabled(el) || el.readOnly || String((el.getAttribute && el.getAttribute('aria-readonly')) || '').trim().toLowerCase() === 'true') return {{ok: false, error: 'element became disabled or read-only before Enter', page_url: origUrl}};"
                        f"if (tag === 'input' && nonTextTypes.includes(String(el.type || 'text').toLowerCase())) return {{ok: false, error: 'input type is not text-editable before Enter', page_url: origUrl}};"
                        f"if (!(tag === 'input' || tag === 'textarea' || el.isContentEditable)) return {{ok: false, error: 'element is not text-editable before Enter', page_url: origUrl}};"
                        f"if (document.activeElement && document.activeElement !== el) {{"
                        f"  return {{ok: false, error: 'focus shifted before Enter', page_url: origUrl}};"
                        f"}}"
                        f"const got = ((tag === 'input' || tag === 'textarea') ? String(el.value) : String(el.textContent || ''));"
                        f"if (got !== want) return {{ok: false, error: 'field value changed before Enter', page_url: origUrl}};"
                        f"if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {{"
                        f"  if (typeof window.__glideClearEnterGuard === 'function') {{ try {{ window.__glideClearEnterGuard(); }} catch (_) {{}} }}"
                        f"  window.__glideEnterGuardTripped = '';"
                        f"  let _focusLost = '';"
                        f"  let _eCleaned = false;"
                        f"  const _eTypes = ['keydown', 'keypress', 'submit'];"
                        f"  const _cleanupE = () => {{"
                        f"    if (_eCleaned) return;"
                        f"    _eCleaned = true;"
                        f"    for (let i = 0; i < _eTypes.length; i += 1) {{ try {{ window.removeEventListener(_eTypes[i], _guardE, true); }} catch (_) {{}} }}"
                        f"    try {{ window.removeEventListener('focusin', _focusE, true); }} catch (_) {{}}"
                        f"    try {{ window.removeEventListener('blur', _blurE, true); }} catch (_) {{}}"
                        f"  }};"
                        f"  const _focusE = (ev) => {{ if (ev && ev.target && ev.target !== el) _focusLost = 'focus shifted before Enter'; }};"
                        f"  const _blurE = (ev) => {{ if (ev && ev.target === el) _focusLost = 'focus shifted before Enter'; }};"
                        f"  const _guardE = (ev) => {{"
                        f"    let err = _focusLost;"
                        f"    const nowU = String((typeof location !== 'undefined' && location && location.href) || '');"
                        f"    if (!err && (!el || !el.isConnected)) err = 'element detached before Enter';"
                        f"    else if (!err && origUrl && nowU !== origUrl) err = 'page URL changed before Enter';"
                        f"    else if (!err && (isDisabled(el) || el.readOnly || String((el.getAttribute && el.getAttribute('aria-readonly')) || '').trim().toLowerCase() === 'true')) err = 'element became disabled or read-only before Enter';"
                        f"    else if (!err && document.activeElement && document.activeElement !== el) err = 'focus shifted before Enter';"
                        f"    else if (!err && ev && ev.target && ev.type !== 'submit' && ev.target !== el && (!el.contains || !el.contains(ev.target))) err = 'focus shifted before Enter';"
                        f"    else if (!err && typeof meta.editSig === 'string' && nodeMeta(el).editSig !== meta.editSig) err = 'target DOM changed before Enter';"
                        f"    else if (!err) {{"
                        f"      const g2 = ((tag === 'input' || tag === 'textarea') ? String(el.value) : String(el.textContent || ''));"
                        f"      if (g2 !== want) err = 'field value changed before Enter';"
                        f"    }}"
                        f"    if (err) {{"
                        f"      window.__glideEnterGuardTripped = err;"
                        f"      if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();"
                        f"      if (ev && typeof ev.stopImmediatePropagation === 'function') ev.stopImmediatePropagation();"
                        f"    }}"
                        f"  }};"
                        f"  for (let i = 0; i < _eTypes.length; i += 1) window.addEventListener(_eTypes[i], _guardE, true);"
                        f"  window.addEventListener('focusin', _focusE, true);"
                        f"  window.addEventListener('blur', _blurE, true);"
                        f"  window.__glideClearEnterGuard = _cleanupE;"
                        f"  if (typeof setTimeout === 'function') setTimeout(_cleanupE, 1500);"
                        f"}}"
                        f"return {{ok: true, page_url: origUrl}};"
                        f"}})()"
                    )
                # ONE unified single-WS execution path for ALL fills (with or without Enter).
                async with self._open_ws(ws_url) as ws:
                    seq = 0
                    pending_rel_k: tuple[str, dict[str, Any]] | None = None
                    nav_aborted_f: str | None = None
                    armed_nav_f = True
                    exp_nav_f = exp_tab_url
                    loop = asyncio.get_running_loop()

                    async def _req(
                        method: str,
                        params: dict[str, Any],
                        *,
                        release_on_send: tuple[str, dict[str, Any]] | None = None,
                        is_release_send: bool = False,
                    ) -> dict[str, Any]:
                        nonlocal seq, pending_rel_k, nav_aborted_f
                        seq += 1
                        my_id = seq
                        payload = json.dumps({"id": my_id, "method": method, "params": params})
                        if is_release_send:
                            pending_rel_k = None
                            send_task = asyncio.ensure_future(ws.send(payload))
                            try:
                                await asyncio.shield(send_task)
                            except asyncio.CancelledError:
                                try:
                                    await asyncio.wait_for(send_task, timeout=0.5)
                                except Exception:
                                    pass
                                raise
                        else:
                            # Arm release BEFORE `await ws.send(...)` so cancellation during send drain releases cleanly!
                            if release_on_send is not None:
                                pending_rel_k = release_on_send
                            await ws.send(payload)
                        deadline = loop.time() + 4.0
                        while True:
                            rem = deadline - loop.time()
                            if rem <= 0:
                                raise TimeoutError(f"CDP {method} timed out")
                            raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                            msg = json.loads(raw)
                            if armed_nav_f and "id" not in msg and isinstance(msg.get("method"), str):
                                ev_m = msg["method"]
                                ev_p = msg.get("params") or {}
                                if ev_m == "Page.frameNavigated":
                                    fr = ev_p.get("frame") or {}
                                    if not fr.get("parentId"):
                                        fu = str(fr.get("url") or "")
                                        if not exp_nav_f or (fu and _norm_url(fu) != exp_nav_f):
                                            nav_aborted_f = "page navigated away before Enter"
                                elif ev_m == "Page.navigatedWithinDocument":
                                    nu_ev = str(ev_p.get("url") or "")
                                    if not exp_nav_f or (nu_ev and _norm_url(nu_ev) != exp_nav_f):
                                        nav_aborted_f = "page navigated away before Enter"
                                elif ev_m == "Target.targetInfoChanged":
                                    ti_ev = ev_p.get("targetInfo") or {}
                                    ti_id = str(ti_ev.get("targetId") or "")
                                    ti_u = str(ti_ev.get("url") or "")
                                    if (not ti_id or ti_id == page_id) and ti_u and exp_nav_f and _norm_url(ti_u) != exp_nav_f:
                                        nav_aborted_f = "target URL changed before Enter"
                                elif ev_m in (
                                    "Page.frameStartedNavigating",
                                    "Page.frameStartedLoading",
                                    "Page.frameRequestedNavigation",
                                    "Runtime.executionContextDestroyed",
                                    "Runtime.executionContextsCleared",
                                ):
                                    nav_aborted_f = f"page navigation event ({ev_m}) before Enter"
                            if msg.get("id") == my_id:
                                if msg.get("error"):
                                    raise RuntimeError(str(msg["error"].get("message") or msg["error"]))
                                return msg.get("result") or {}

                    try:
                        if not await _guard_ok():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": live_page_url}
                        f_res = await _req("Runtime.evaluate", {"expression": js_fill, "returnByValue": True, "awaitPromise": True})
                        if f_res.get("exceptionDetails"):
                            exc = f_res["exceptionDetails"].get("exception") or {}
                            raise RuntimeError(str(exc.get("description") or f_res["exceptionDetails"].get("text") or "JS error"))
                        fill_val = (f_res.get("result") or {}).get("value")
                        ref_orig_url_f = str((self._ref_meta.get(ref) or {}).get("tab_url") or "") if ref else ""
                        fill_page_url = str((fill_val or {}).get("page_url") or "") if isinstance(fill_val, dict) else ""
                        if fill_page_url:
                            confirmed_live_url = fill_page_url
                            self._record_seen_tab(page_id, url=fill_page_url)
                            if page_id and not prev_known_url:
                                prev_t_hf, _ = self._tab_info.get(page_id, ("", ""))
                                self._tab_info[page_id] = (prev_t_hf, fill_page_url)
                        fill_url = fill_page_url or origin_page_url
                        if fill_url and not exp_nav_f:
                            exp_nav_f = _norm_url(fill_url)
                        if not isinstance(fill_val, dict) or not fill_val.get("ok"):
                            fail_url_f = ref_orig_url_f or fill_page_url or origin_page_url
                            return {"ok": False, "error": str((fill_val or {}).get("error") or "fill failed"), "tab_id": page_id, "tab_url": fail_url_f}
                        origin_page_url = ref_orig_url_f or fill_url
                        live_page_url = origin_page_url
                        if not enter:
                            return {"ok": True, "mode": "cdp", "tab_id": page_id, "tab_url": fill_url, "value": fill_val.get("value", "")}
                        if nav_aborted_f:
                            return {"ok": False, "error": nav_aborted_f, "tab_id": page_id, "tab_url": fill_url}
                        if not await _guard_ok():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": fill_url}
                        # Verify live tab-list state BEFORE final focus/DOM/URL recheck (fail CLOSED on empty/error/mismatch!)
                        # so neither navigation nor focus shifts during tab verification can misdirect Enter!
                        if fill_url and page_id:
                            try:
                                try:
                                    base_chk_f, live_chk_f = await self._discover_pages(update_cache=False)
                                except TypeError:
                                    base_chk_f, live_chk_f = await self._discover_pages()
                            except Exception as exc_df:
                                return {"ok": False, "error": f"tab discovery failed before Enter: {exc_df}", "tab_id": page_id, "tab_url": fill_url}
                            if not live_chk_f:
                                return {"ok": False, "error": "tab discovery returned empty list before Enter", "tab_id": page_id, "tab_url": fill_url}
                            lpg_f = next((pg for pg in live_chk_f if str(pg.get("id") or "") == page_id), None)
                            if lpg_f is None:
                                return {"ok": False, "error": "target tab closed before Enter", "tab_id": page_id, "tab_url": fill_url}
                            lu_f = str(lpg_f.get("url") or "")
                            if (live_disc_url and not lu_f) or (lu_f and _norm_url(lu_f) != _norm_url(fill_url)):
                                return {"ok": False, "error": "tab navigated away before Enter", "tab_id": page_id, "tab_url": fill_url}
                        if nav_aborted_f:
                            return {"ok": False, "error": nav_aborted_f, "tab_id": page_id, "tab_url": fill_url}
                        v_res = await _req("Runtime.evaluate", {"expression": _build_verify_focus_js(fill_url), "returnByValue": True})
                        if nav_aborted_f:
                            return {"ok": False, "error": nav_aborted_f, "tab_id": page_id, "tab_url": fill_url}
                        vv = (v_res.get("result") or {}).get("value")
                        if not isinstance(vv, dict) or not vv.get("ok"):
                            return {"ok": False, "error": str((vv or {}).get("error") or "focus shifted before Enter"), "tab_id": page_id, "tab_url": fill_url}
                        # Synchronous zero-yield abort check immediately before Enter so neither
                        # focus shifts during gate wait nor late abort during focus check can submit another field!
                        if is_aborted is not None and is_aborted():
                            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": fill_url}
                        armed_nav_f = False
                        kd_p = {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}
                        ku_p = {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}
                        await _req("Input.dispatchKeyEvent", kd_p, release_on_send=("Input.dispatchKeyEvent", ku_p))
                        await _req("Input.dispatchKeyEvent", ku_p, is_release_send=True)
                        try:
                            eg_res = await asyncio.wait_for(
                                _req(
                                    "Runtime.evaluate",
                                    {
                                        "expression": "(() => { const t = String(window.__glideEnterGuardTripped || ''); if (typeof window.__glideClearEnterGuard === 'function') { try { window.__glideClearEnterGuard(); } catch (_) {} } window.__glideEnterGuardTripped = ''; return t; })()",
                                        "returnByValue": True,
                                    },
                                ),
                                timeout=0.25,
                            )
                            eg_tripped = str(((eg_res.get("result") or {}).get("value")) or "")
                            if eg_tripped:
                                return {"ok": False, "error": eg_tripped, "tab_id": page_id, "tab_url": fill_url}
                        except Exception:
                            pass
                        return {"ok": True, "mode": "cdp", "tab_id": page_id, "tab_url": fill_url, "value": fill_val.get("value", "")}
                    except Exception:
                        # NEVER query post-exception `location.href` after a CDP protocol/internal error:
                        # navigation during evaluation would report the destination URL instead of the source!
                        raise
                    finally:
                        if pending_rel_k is not None:
                            rm, rp = pending_rel_k
                            pending_rel_k = None
                            try:
                                seq += 1
                                await asyncio.shield(
                                    asyncio.wait_for(
                                        ws.send(json.dumps({"id": seq, "method": rm, "params": rp})),
                                        timeout=0.5,
                                    )
                                )
                            except Exception:
                                pass
            return {"ok": False, "error": f"unsupported browser action: {act}", "tab_id": page_id, "tab_url": origin_page_url}
        except InterruptedError:
            err_tab_url = confirmed_live_url or origin_page_url
            return {"ok": False, "error": "aborted", "tab_id": page_id, "tab_url": err_tab_url}
        except Exception as exc:  # noqa: BLE001
            err_tab_url = confirmed_live_url or origin_page_url
            return {"ok": False, "error": f"CDP error: {exc}", "tab_id": page_id, "tab_url": err_tab_url}

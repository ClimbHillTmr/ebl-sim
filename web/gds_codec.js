/* Pure-Browser Binary GDSII (.gds) Stream Reader & Dose-Datatype Exporter
 * MIT License — Clean-Room Open-Source GDSII Stream Module (Zero Server / Zero External Dependencies)
 *
 * GDSII Delivery Specification:
 *   - Record UNITS: userUnitsPerDbu = 1e-4 (1 user unit = 1 um), metersPerDbu = 1e-10 (1 DBU = 0.1 nm)
 *   - Reader supports multi-vertex BOUNDARY polygons, PATH outlines, and SREF/AREF cell hierarchy
 *   - Layer: configurable integer (default Layer 1)
 *   - Dose Encoding: N-level linear DAC mapped to GDSII DATATYPE 0..32767
 *   - Companion Dose Tables:
 *       1) `<geometry>__<solver>.dose_table.json` (structured metadata + `{ "0": D_0, ... }`)
 *       2) `<geometry>__<solver>.dose_table.csv`  (2-column `datatype,relative_dose_multiplier`)
 */
(function (global) {
  "use strict";

  function readGdsReal8(view, offset) {
    const b0 = view.getUint8(offset);
    let mant = 0.0;
    for (let k = 1; k < 8; k++) {
      mant = mant * 256.0 + view.getUint8(offset + k);
    }
    if (mant === 0.0) return 0.0;
    const sign = b0 & 0x80 ? -1.0 : 1.0;
    const exp16 = (b0 & 0x7f) - 64;
    return sign * (mant / Math.pow(2, 56)) * Math.pow(16, exp16);
  }

  function writeGdsReal8(view, offset, value) {
    if (value === 0 || !Number.isFinite(value)) {
      for (let k = 0; k < 8; k++) view.setUint8(offset + k, 0);
      return;
    }
    const signBit = value < 0 ? 0x80 : 0x00;
    let absVal = Math.abs(value);
    let exp16 = 0;
    while (absVal >= 1.0) {
      absVal /= 16.0;
      exp16++;
    }
    while (absVal < 1.0 / 16.0) {
      absVal *= 16.0;
      exp16--;
    }
    let mant = Math.round(absVal * Math.pow(2, 56));
    if (mant >= Math.pow(2, 56)) {
      mant /= 16.0;
      exp16++;
    }
    view.setUint8(offset, signBit | ((exp16 + 64) & 0x7f));
    for (let k = 7; k >= 1; k--) {
      view.setUint8(offset + k, mant & 0xff);
      mant = Math.floor(mant / 256.0);
    }
  }

  function readGdsAscii(view, offset, length) {
    let s = "";
    for (let k = 0; k < length; k++) {
      const ch = view.getUint8(offset + k);
      if (ch === 0) break;
      s += String.fromCharCode(ch);
    }
    return s.trim();
  }

  function stripClosingDuplicate(pts) {
    if (pts.length >= 4) {
      const first = pts[0];
      const last = pts[pts.length - 1];
      if (Math.abs(first[0] - last[0]) < 1e-12 && Math.abs(first[1] - last[1]) < 1e-12) {
        return pts.slice(0, pts.length - 1);
      }
    }
    return pts;
  }

  function pathToPolygonPts(pts, widthDbu, pathType) {
    if (!pts || pts.length < 2 || !(widthDbu > 0)) return null;
    const hw = 0.5 * widthDbu;
    const extStart = pathType === 1 || pathType === 2 ? hw : 0.0;
    const extEnd = pathType === 1 || pathType === 2 ? hw : 0.0;

    // Deduplicate consecutive identical points
    const clean = [pts[0]];
    for (let i = 1; i < pts.length; i++) {
      const prev = clean[clean.length - 1];
      if (Math.hypot(pts[i][0] - prev[0], pts[i][1] - prev[1]) > 1e-9) {
        clean.push(pts[i]);
      }
    }
    if (clean.length < 2) return null;

    const segs = [];
    for (let i = 0; i < clean.length - 1; i++) {
      const dx = clean[i + 1][0] - clean[i][0];
      const dy = clean[i + 1][1] - clean[i][1];
      const len = Math.hypot(dx, dy);
      if (len <= 1e-9) continue;
      const ux = dx / len;
      const uy = dy / len;
      segs.push({ ux, uy, nx: -uy, ny: ux });
    }
    if (segs.length === 0) return null;

    const left = [];
    const right = [];
    const nV = clean.length;
    for (let i = 0; i < nV; i++) {
      const p = clean[i];
      if (i === 0) {
        const s = segs[0];
        const bx = p[0] - extStart * s.ux;
        const by = p[1] - extStart * s.uy;
        left.push([bx + hw * s.nx, by + hw * s.ny]);
        right.push([bx - hw * s.nx, by - hw * s.ny]);
      } else if (i === nV - 1) {
        const s = segs[segs.length - 1];
        const ex = p[0] + extEnd * s.ux;
        const ey = p[1] + extEnd * s.uy;
        left.push([ex + hw * s.nx, ey + hw * s.ny]);
        right.push([ex - hw * s.nx, ey - hw * s.ny]);
      } else {
        const s0 = segs[i - 1];
        const s1 = segs[i];
        const bx = s0.nx + s1.nx;
        const by = s0.ny + s1.ny;
        const bLen = Math.hypot(bx, by);
        const dot = s0.nx * s1.nx + s0.ny * s1.ny;
        if (bLen > 1e-6 && dot > -0.8) {
          const mx = bx / bLen;
          const my = by / bLen;
          const miter = hw / Math.max(0.25, mx * s0.nx + my * s0.ny);
          const capped = Math.min(miter, 4.0 * hw);
          left.push([p[0] + capped * mx, p[1] + capped * my]);
          right.push([p[0] - capped * mx, p[1] - capped * my]);
        } else {
          left.push([p[0] + hw * s0.nx, p[1] + hw * s0.ny]);
          left.push([p[0] + hw * s1.nx, p[1] + hw * s1.ny]);
          right.push([p[0] - hw * s0.nx, p[1] - hw * s0.ny]);
          right.push([p[0] - hw * s1.nx, p[1] - hw * s1.ny]);
        }
      }
    }

    const poly = left.concat(right.reverse());
    return poly.length >= 3 ? poly : null;
  }

  function applyTransform(pts, tx, ty, reflectX, mag, angleDeg) {
    const rad = (angleDeg * Math.PI) / 180.0;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);
    const out = new Array(pts.length);
    for (let i = 0; i < pts.length; i++) {
      let x = pts[i][0] * mag;
      let y = (reflectX ? -pts[i][1] : pts[i][1]) * mag;
      const rx = x * cosA - y * sinA + tx;
      const ry = x * sinA + y * cosA + ty;
      out[i] = [rx, ry];
    }
    return out;
  }

  function parseGdsBuffer(arrayBuffer, targetLayer) {
    const view = new DataView(arrayBuffer);
    const len = view.byteLength;
    let pos = 0;
    let metersPerDbu = 1e-9;

    const structs = new Map();
    const structOrder = [];
    const referencedNames = new Set();

    let curStruct = null;
    let elemKind = null; // "boundary" | "path" | "sref" | "aref" | null
    let curLayer = 0;
    let curPts = null;
    let curWidth = 0;
    let curPathType = 0;
    let curSname = "";
    let curStrans = 0;
    let curMag = 1.0;
    let curAngle = 0.0;
    let curCols = 1;
    let curRows = 1;

    const resetElement = () => {
      elemKind = null;
      curLayer = 0;
      curPts = null;
      curWidth = 0;
      curPathType = 0;
      curSname = "";
      curStrans = 0;
      curMag = 1.0;
      curAngle = 0.0;
      curCols = 1;
      curRows = 1;
    };

    while (pos + 4 <= len) {
      const recLen = view.getUint16(pos, false);
      if (recLen < 4 || pos + recLen > len) break;
      const recType = view.getUint8(pos + 2);
      const dataLen = recLen - 4;
      const dOff = pos + 4;

      if (recType === 0x03 && dataLen >= 16) {
        metersPerDbu = readGdsReal8(view, dOff + 8);
      } else if (recType === 0x05) {
        // BGNSTR
        curStruct = { name: "", polys: [], refs: [] };
        resetElement();
      } else if (curStruct && recType === 0x06 && dataLen > 0) {
        // STRNAME
        curStruct.name = readGdsAscii(view, dOff, dataLen);
      } else if (recType === 0x07) {
        // ENDSTR
        if (curStruct) {
          const name = curStruct.name || `__STR_${structOrder.length}`;
          curStruct.name = name;
          structs.set(name, curStruct);
          structOrder.push(name);
          curStruct = null;
        }
        resetElement();
      } else if (recType === 0x08) {
        // BOUNDARY
        resetElement();
        elemKind = "boundary";
      } else if (recType === 0x09) {
        // PATH
        resetElement();
        elemKind = "path";
      } else if (recType === 0x0a) {
        // SREF
        resetElement();
        elemKind = "sref";
      } else if (recType === 0x0b) {
        // AREF
        resetElement();
        elemKind = "aref";
      } else if (elemKind && recType === 0x0d && dataLen >= 2) {
        curLayer = view.getInt16(dOff, false);
      } else if (elemKind === "path" && recType === 0x0f && dataLen >= 4) {
        curWidth = Math.abs(view.getInt32(dOff, false));
      } else if (elemKind === "path" && recType === 0x21 && dataLen >= 2) {
        curPathType = view.getInt16(dOff, false);
      } else if ((elemKind === "sref" || elemKind === "aref") && recType === 0x12 && dataLen > 0) {
        curSname = readGdsAscii(view, dOff, dataLen);
      } else if ((elemKind === "sref" || elemKind === "aref") && recType === 0x1a && dataLen >= 2) {
        curStrans = view.getUint16(dOff, false);
      } else if ((elemKind === "sref" || elemKind === "aref") && recType === 0x1b && dataLen >= 8) {
        const m = readGdsReal8(view, dOff);
        if (Number.isFinite(m) && m > 0) curMag = m;
      } else if ((elemKind === "sref" || elemKind === "aref") && recType === 0x1c && dataLen >= 8) {
        const a = readGdsReal8(view, dOff);
        if (Number.isFinite(a)) curAngle = a;
      } else if (elemKind === "aref" && recType === 0x13 && dataLen >= 4) {
        curCols = Math.max(1, view.getInt16(dOff, false));
        curRows = Math.max(1, view.getInt16(dOff + 2, false));
      } else if (elemKind && recType === 0x10 && dataLen >= 8) {
        const nPts = Math.floor(dataLen / 8);
        const pts = new Array(nPts);
        for (let k = 0; k < nPts; k++) {
          pts[k] = [view.getInt32(dOff + k * 8, false), view.getInt32(dOff + k * 8 + 4, false)];
        }
        curPts = pts;
      } else if (recType === 0x11) {
        // ENDEL
        if (!curStruct) {
          curStruct = { name: "__ANON_TOP__", polys: [], refs: [] };
        }
        if (elemKind === "boundary" && curPts && curPts.length >= 3) {
          const polyPts = stripClosingDuplicate(curPts);
          if (polyPts.length >= 3) {
            curStruct.polys.push({ layer: curLayer, pts: polyPts });
          }
        } else if (elemKind === "path" && curPts && curPts.length >= 2 && curWidth > 0) {
          const polyPts = pathToPolygonPts(curPts, curWidth, curPathType);
          if (polyPts && polyPts.length >= 3) {
            curStruct.polys.push({ layer: curLayer, pts: polyPts });
          }
        } else if ((elemKind === "sref" || elemKind === "aref") && curSname && curPts && curPts.length >= 1) {
          referencedNames.add(curSname);
          curStruct.refs.push({
            kind: elemKind,
            sname: curSname,
            reflectX: (curStrans & 0x8000) !== 0,
            mag: curMag,
            angleDeg: curAngle,
            cols: curCols,
            rows: curRows,
            xy: curPts,
          });
        }
        resetElement();
      }
      pos += recLen;
    }

    if (curStruct) {
      const name = curStruct.name || `__STR_${structOrder.length}`;
      curStruct.name = name;
      structs.set(name, curStruct);
      structOrder.push(name);
    }

    const roots = structOrder.filter((n) => !referencedNames.has(n));
    const topNames = roots.length > 0 ? roots : structOrder.length > 0 ? [structOrder[structOrder.length - 1]] : [];

    const rawPolysDbu = [];
    const filterLayer = targetLayer === null || targetLayer === undefined ? null : targetLayer;

    const flatten = (name, depth, transformFn) => {
      if (depth > 64) return;
      const st = structs.get(name);
      if (!st) return;
      for (const poly of st.polys) {
        if (filterLayer === null || poly.layer === filterLayer) {
          rawPolysDbu.push(transformFn(poly.pts));
        }
      }
      for (const ref of st.refs) {
        const p0 = ref.xy[0];
        if (ref.kind === "sref" || ref.xy.length < 3) {
          const tx0 = p0[0];
          const ty0 = p0[1];
          flatten(ref.sname, depth + 1, (pts) =>
            transformFn(applyTransform(pts, tx0, ty0, ref.reflectX, ref.mag, ref.angleDeg))
          );
        } else {
          const pCol = ref.xy[1];
          const pRow = ref.xy[2];
          const dxCol = (pCol[0] - p0[0]) / ref.cols;
          const dyCol = (pCol[1] - p0[1]) / ref.cols;
          const dxRow = (pRow[0] - p0[0]) / ref.rows;
          const dyRow = (pRow[1] - p0[1]) / ref.rows;
          for (let ic = 0; ic < ref.cols; ic++) {
            for (let ir = 0; ir < ref.rows; ir++) {
              const tx = p0[0] + ic * dxCol + ir * dxRow;
              const ty = p0[1] + ic * dyCol + ir * dyRow;
              flatten(ref.sname, depth + 1, (pts) =>
                transformFn(applyTransform(pts, tx, ty, ref.reflectX, ref.mag, ref.angleDeg))
              );
            }
          }
        }
      }
    };

    for (const rootName of topNames) {
      flatten(rootName, 0, (pts) => pts);
    }

    if (rawPolysDbu.length === 0) {
      throw new Error(`No polygons found on layer ${filterLayer ?? "any"} in GDSII stream.`);
    }

    const scaleToNm = metersPerDbu * 1e9;
    let gx0 = Infinity, gy0 = Infinity, gx1 = -Infinity, gy1 = -Infinity;
    const polysNmRaw = rawPolysDbu.map((poly) => {
      const pNm = new Array(poly.length);
      for (let i = 0; i < poly.length; i++) {
        const x = poly[i][0] * scaleToNm;
        const y = poly[i][1] * scaleToNm;
        pNm[i] = [x, y];
        if (x < gx0) gx0 = x;
        if (x > gx1) gx1 = x;
        if (y < gy0) gy0 = y;
        if (y > gy1) gy1 = y;
      }
      return pNm;
    });

    const cx = 0.5 * (gx0 + gx1);
    const cy = 0.5 * (gy0 + gy1);
    const centredPolys = polysNmRaw.map((poly) =>
      poly.map((pt) => [
        Number((pt[0] - cx).toFixed(4)),
        Number((pt[1] - cy).toFixed(4)),
      ])
    );

    const centredRects = centredPolys.map((poly) => {
      let xMin = Infinity, yMin = Infinity, xMax = -Infinity, yMax = -Infinity;
      for (let i = 0; i < poly.length; i++) {
        const x = poly[i][0];
        const y = poly[i][1];
        if (x < xMin) xMin = x;
        if (x > xMax) xMax = x;
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
      return [xMin, yMin, xMax, yMax];
    });

    return {
      polygonsNm: centredPolys,
      rectsNm: centredRects,
      spanXNm: Number((gx1 - gx0).toFixed(3)),
      spanYNm: Number((gy1 - gy0).toFixed(3)),
      originNm: [Number(cx.toFixed(4)), Number(cy.toFixed(4))],
      dbuNm: Number(scaleToNm.toFixed(6)),
      topCellName: topNames[0] || "",
    };
  }

  function exportCoalescedGdsBinary(
    coalescedRects,
    ny,
    nx,
    dxNm,
    layer = 1,
    cellName = "PEC_TOP",
    originNm = [0, 0]
  ) {
    const chunks = [];
    const pushRec = (recType, dataType, payloadBytes) => {
      const evenLen = payloadBytes.length + (payloadBytes.length % 2);
      const buf = new ArrayBuffer(4 + evenLen);
      const v = new DataView(buf);
      v.setUint16(0, 4 + evenLen, false);
      v.setUint8(2, recType);
      v.setUint8(3, dataType);
      const u8 = new Uint8Array(buf, 4);
      u8.set(payloadBytes);
      chunks.push(new Uint8Array(buf));
    };

    const asciiBytes = (s) => new TextEncoder().encode(s);
    const i16Bytes = (arr) => {
      const b = new ArrayBuffer(arr.length * 2);
      const v = new DataView(b);
      arr.forEach((val, i) => v.setInt16(i * 2, val, false));
      return new Uint8Array(b);
    };
    const i32Bytes = (arr) => {
      const b = new ArrayBuffer(arr.length * 4);
      const v = new DataView(b);
      arr.forEach((val, i) => v.setInt32(i * 4, val, false));
      return new Uint8Array(b);
    };

    const dtStamp = [2026, 12, 24, 0, 0, 0, 2026, 12, 24, 0, 0, 0];
    pushRec(0x00, 0x02, i16Bytes([600]));
    pushRec(0x01, 0x02, i16Bytes(dtStamp));
    pushRec(0x02, 0x06, asciiBytes("EBL_SIM_PEC"));

    const unitsBuf = new ArrayBuffer(16);
    const uv = new DataView(unitsBuf);
    writeGdsReal8(uv, 0, 1e-4); // 1 DBU = 1e-4 user units (user unit = 1 um)
    writeGdsReal8(uv, 8, 1e-10); // 1 DBU = 0.1 nm (1e-10 m)
    pushRec(0x03, 0x05, new Uint8Array(unitsBuf));

    pushRec(0x05, 0x02, i16Bytes(dtStamp));
    pushRec(0x06, 0x06, asciiBytes(cellName));

    const doseTable = {};
    const originXNm = Array.isArray(originNm) && Number.isFinite(originNm[0]) ? originNm[0] : 0.0;
    const originYNm = Array.isArray(originNm) && Number.isFinite(originNm[1]) ? originNm[1] : 0.0;
    const dbuPerNm = 10.0; // 0.1 nm DBU

    for (const r of coalescedRects) {
      const dt = Math.max(0, Math.min(32767, r.lv - 1));
      doseTable[String(dt)] = Number(r.dose.toFixed(6));
      const x0Nm = (r.x0 - 0.5 * nx) * dxNm + originXNm;
      const x1Nm = (r.x1 - 0.5 * nx) * dxNm + originXNm;
      const y0Nm = (r.y0 - 0.5 * ny) * dxNm + originYNm;
      const y1Nm = (r.y1 - 0.5 * ny) * dxNm + originYNm;
      const x0Dbu = Math.round(x0Nm * dbuPerNm);
      const x1Dbu = Math.round(x1Nm * dbuPerNm);
      const y0Dbu = Math.round(y0Nm * dbuPerNm);
      const y1Dbu = Math.round(y1Nm * dbuPerNm);

      pushRec(0x08, 0x00, new Uint8Array(0));
      pushRec(0x0d, 0x02, i16Bytes([layer]));
      pushRec(0x0e, 0x02, i16Bytes([dt]));
      pushRec(
        0x10,
        0x03,
        i32Bytes([x0Dbu, y0Dbu, x1Dbu, y0Dbu, x1Dbu, y1Dbu, x0Dbu, y1Dbu, x0Dbu, y0Dbu])
      );
      pushRec(0x11, 0x00, new Uint8Array(0));
    }

    pushRec(0x07, 0x00, new Uint8Array(0));
    pushRec(0x04, 0x00, new Uint8Array(0));

    const totalBytes = chunks.reduce((s, c) => s + c.length, 0);
    const merged = new Uint8Array(totalBytes);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    return {
      gdsBytes: merged,
      doseTable,
      gdsSpec: {
        layer,
        cell_name: cellName,
        user_unit_um: 1.0,
        user_units_per_dbu: 1e-4,
        dbu_nm: 0.1,
        meters_per_dbu: 1e-10,
        dose_encoding: "GDSII DATATYPE 0..32767 -> relative_dose_multiplier",
      },
    };
  }

  function formatDoseTableCsv(doseTable) {
    const entries = Object.entries(doseTable).sort((a, b) => Number(a[0]) - Number(b[0]));
    const lines = ["datatype,relative_dose_multiplier"];
    for (const [dt, mult] of entries) {
      lines.push(`${dt},${Number(mult).toFixed(6)}`);
    }
    return lines.join("\n") + "\n";
  }

  global.EblGdsCodec = {
    parseGdsBuffer,
    exportCoalescedGdsBinary,
    formatDoseTableCsv,
  };
})(typeof window !== "undefined" ? window : globalThis);

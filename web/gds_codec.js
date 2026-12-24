/* Pure-Browser Binary GDSII (.gds) Stream Reader & Dose-Datatype Exporter
 * MIT License — Clean-Room Open-Source GDSII Stream Module (Zero Server / Zero External Dependencies)
 *
 * GDSII Delivery Specification:
 *   - Record UNITS: userUnitsPerDbu = 1e-3 (1 user unit = 1 um), metersPerDbu = 1e-9 (1 DBU = 1 nm)
 *   - Layer: configurable integer (default Layer 1)
 *   - Dose Encoding: N-level linear DAC mapped to GDSII DATATYPE 0..(N-1)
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

  function parseGdsBuffer(arrayBuffer, targetLayer) {
    const view = new DataView(arrayBuffer);
    const len = view.byteLength;
    let pos = 0;
    let metersPerDbu = 1e-9;
    const rawBoxesDbu = [];

    let inBoundary = false;
    let curLayer = 0;
    let curCoords = null;

    while (pos + 4 <= len) {
      const recLen = view.getUint16(pos, false);
      if (recLen < 4 || pos + recLen > len) break;
      const recType = view.getUint8(pos + 2);
      const dataLen = recLen - 4;
      const dOff = pos + 4;

      if (recType === 0x03 && dataLen >= 16) {
        metersPerDbu = readGdsReal8(view, dOff + 8);
      } else if (recType === 0x08) {
        inBoundary = true;
        curLayer = 0;
        curCoords = null;
      } else if (inBoundary && recType === 0x0d && dataLen >= 2) {
        curLayer = view.getInt16(dOff, false);
      } else if (inBoundary && recType === 0x10 && dataLen >= 16) {
        const nPts = Math.floor(dataLen / 8);
        let xMin = Infinity, yMin = Infinity, xMax = -Infinity, yMax = -Infinity;
        for (let k = 0; k < nPts; k++) {
          const x = view.getInt32(dOff + k * 8, false);
          const y = view.getInt32(dOff + k * 8 + 4, false);
          if (x < xMin) xMin = x;
          if (x > xMax) xMax = x;
          if (y < yMin) yMin = y;
          if (y > yMax) yMax = y;
        }
        if (xMax > xMin && yMax > yMin) curCoords = [xMin, yMin, xMax, yMax];
      } else if (recType === 0x11) {
        if (inBoundary && curCoords && (targetLayer === null || curLayer === targetLayer)) {
          rawBoxesDbu.push(curCoords);
        }
        inBoundary = false;
      }
      pos += recLen;
    }

    if (rawBoxesDbu.length === 0) {
      throw new Error(`No polygons found on layer ${targetLayer ?? "any"} in GDSII stream.`);
    }

    const scaleToNm = metersPerDbu * 1e9;
    let gx0 = Infinity, gy0 = Infinity, gx1 = -Infinity, gy1 = -Infinity;
    const boxesNm = rawBoxesDbu.map((b) => {
      const r = [b[0] * scaleToNm, b[1] * scaleToNm, b[2] * scaleToNm, b[3] * scaleToNm];
      if (r[0] < gx0) gx0 = r[0];
      if (r[1] < gy0) gy0 = r[1];
      if (r[2] > gx1) gx1 = r[2];
      if (r[3] > gy1) gy1 = r[3];
      return r;
    });

    const cx = 0.5 * (gx0 + gx1);
    const cy = 0.5 * (gy0 + gy1);
    const centredRects = boxesNm.map((r) => [
      Number((r[0] - cx).toFixed(3)),
      Number((r[1] - cy).toFixed(3)),
      Number((r[2] - cx).toFixed(3)),
      Number((r[3] - cy).toFixed(3)),
    ]);

    return {
      rectsNm: centredRects,
      spanXNm: Number((gx1 - gx0).toFixed(2)),
      spanYNm: Number((gy1 - gy0).toFixed(2)),
      originNm: [Number(cx.toFixed(3)), Number(cy.toFixed(3))],
      dbuNm: Number(scaleToNm.toFixed(4)),
    };
  }

  function exportCoalescedGdsBinary(coalescedRects, ny, nx, dxNm, layer = 1, cellName = "PEC_TOP") {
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
    writeGdsReal8(uv, 0, 1e-3); // 1 DBU = 1e-3 user units (user unit = 1 um)
    writeGdsReal8(uv, 8, 1e-9); // 1 DBU = 1 nm (1e-9 m)
    pushRec(0x03, 0x05, new Uint8Array(unitsBuf));

    pushRec(0x05, 0x02, i16Bytes(dtStamp));
    pushRec(0x06, 0x06, asciiBytes(cellName));

    const doseTable = {};
    const hx = Math.floor(nx / 2);
    const hy = Math.floor(ny / 2);

    for (const r of coalescedRects) {
      const dt = Math.max(0, Math.min(255, r.lv - 1));
      doseTable[String(dt)] = Number(r.dose.toFixed(6));
      const x0Dbu = Math.round((r.x0 - hx - 0.5) * dxNm);
      const x1Dbu = Math.round((r.x1 - hx - 0.5) * dxNm);
      const y0Dbu = Math.round((r.y0 - hy - 0.5) * dxNm);
      const y1Dbu = Math.round((r.y1 - hy - 0.5) * dxNm);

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
        dbu_nm: 1.0,
        meters_per_dbu: 1e-9,
        dose_encoding: "GDSII DATATYPE 0..(N-1) -> relative_dose_multiplier",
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

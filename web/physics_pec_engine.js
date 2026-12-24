/* Clean-Room Client-Side EBL Physics, 2D Open-FFT, 3D Mack Oracle & Literature/OSS PEC Engine
 * MIT License — Clean-Room Open-Source Textbook EBL Exposure & Literature PEC Engine
 *
 * Verified Literature & Open-Source Provenance:
 *  - Chang (1975), J. Vac. Sci. Technol. 12(6), 1271–1275 (DOI: 10.1116/1.568515): Double-Gaussian PSF
 *  - Parikh (1978, 1979), J. Vac. Sci. Technol. 15, 931 & J. Appl. Phys. 50, 4371 (DOI: 10.1063/1.326423): SPECTRE
 *  - Kratschmer (1981), J. Vac. Sci. Technol. 19(4), 1264–1268 (DOI: 10.1116/1.571257): Edge/interior sub-shape SPECTRE
 *  - Chow et al. (1983), J. Vac. Sci. Technol. B 1(4), 1383 (DOI: 10.1116/1.582705) & looninho/pecebl: Periodic FFT PEC
 *  - Mack (1987), J. Electrochem. Soc. 134(1), 148–152 (DOI: 10.1149/1.2100396): 4-parameter resist dissolution rate
 *  - Eisenmann et al. (1993), J. Vac. Sci. Technol. B 11(6), 2741 (DOI: 10.1116/1.586594): PROXECCO convolution PEC
 *  - Ripin, Connors & Nichol (2018–2026), nicholgroup/urpec (urpec_v4.m + fracturePoly.m): 6-iter fixed-point + 4x4 DIVIDEXY
 *  - Yao et al. (2023), Microelectronics Journal 133, 105718 (DOI: 10.1016/j.mejo.2023.105718): Binary shape-adjustment PESA
 */
(function (global) {
  "use strict";

  function nextPow2(n) {
    let p = 1;
    while (p < n) p <<= 1;
    return p;
  }

  // Abramowitz & Stegun 7.1.26 error function (max abs err < 1.5e-7)
  function erf(x) {
    const sign = x < 0 ? -1 : 1;
    const ax = Math.abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly =
      t *
      (0.254829592 +
        t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign * (1.0 - poly * Math.exp(-ax * ax));
  }

  // In-place Radix-2 Cooley-Tukey 1D Complex FFT (n must be power of 2)
  function fft1dRadix2(re, im, invert) {
    const n = re.length;
    let j = 0;
    for (let i = 1; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let tr = re[i]; re[i] = re[j]; re[j] = tr;
        let ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    const angSign = invert ? 2.0 : -2.0;
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (angSign * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0;
        let wIm = 0.0;
        for (let k = 0; k < half; k++) {
          const uIdx = i + k;
          const vIdx = uIdx + half;
          const vr = re[vIdx] * wRe - im[vIdx] * wIm;
          const vi = re[vIdx] * wIm + im[vIdx] * wRe;
          re[vIdx] = re[uIdx] - vr;
          im[vIdx] = im[uIdx] - vi;
          re[uIdx] += vr;
          im[uIdx] += vi;
          const nwRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nwRe;
        }
      }
    }
    if (invert) {
      const invN = 1.0 / n;
      for (let i = 0; i < n; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }

  const _bluesteinCache = new Map();
  function getBluesteinPlan(n) {
    let plan = _bluesteinCache.get(n);
    if (plan) return plan;
    const m = nextPow2(2 * n - 1);
    const cRe = new Float64Array(n);
    const cIm = new Float64Array(n);
    const bRe = new Float64Array(m);
    const bIm = new Float64Array(m);
    for (let k = 0; k < n; k++) {
      const angle = (Math.PI * ((k * k) % (2 * n))) / n;
      const cr = Math.cos(angle);
      const ci = Math.sin(angle);
      cRe[k] = cr;
      cIm[k] = -ci;
      bRe[k] = cr;
      bIm[k] = ci;
      if (k > 0) {
        bRe[m - k] = cr;
        bIm[m - k] = ci;
      }
    }
    fft1dRadix2(bRe, bIm, false);
    plan = { n, m, cRe, cIm, bRe, bIm };
    _bluesteinCache.set(n, plan);
    return plan;
  }

  function fft1d(re, im, invert) {
    const n = re.length;
    if ((n & (n - 1)) === 0) {
      fft1dRadix2(re, im, invert);
      return;
    }
    if (invert) {
      for (let i = 0; i < n; i++) im[i] = -im[i];
    }
    const plan = getBluesteinPlan(n);
    const m = plan.m;
    const aRe = new Float64Array(m);
    const aIm = new Float64Array(m);
    for (let k = 0; k < n; k++) {
      const cr = plan.cRe[k];
      const ci = plan.cIm[k];
      aRe[k] = re[k] * cr - im[k] * ci;
      aIm[k] = re[k] * ci + im[k] * cr;
    }
    fft1dRadix2(aRe, aIm, false);
    for (let k = 0; k < m; k++) {
      const ar = aRe[k];
      const ai = aIm[k];
      aRe[k] = ar * plan.bRe[k] - ai * plan.bIm[k];
      aIm[k] = ar * plan.bIm[k] + ai * plan.bRe[k];
    }
    fft1dRadix2(aRe, aIm, true);
    const invN = invert ? 1.0 / n : 1.0;
    for (let k = 0; k < n; k++) {
      const cr = plan.cRe[k];
      const ci = plan.cIm[k];
      const yr = (aRe[k] * cr - aIm[k] * ci) * invN;
      const yi = (aRe[k] * ci + aIm[k] * cr) * invN;
      re[k] = yr;
      im[k] = invert ? -yi : yi;
    }
  }

  function fft2d(re, im, ny, nx, invert) {
    const rowRe = new Float64Array(nx);
    const rowIm = new Float64Array(nx);
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      for (let x = 0; x < nx; x++) {
        rowRe[x] = re[off + x];
        rowIm[x] = im[off + x];
      }
      fft1d(rowRe, rowIm, invert);
      for (let x = 0; x < nx; x++) {
        re[off + x] = rowRe[x];
        im[off + x] = rowIm[x];
      }
    }
    const colRe = new Float64Array(ny);
    const colIm = new Float64Array(ny);
    for (let x = 0; x < nx; x++) {
      for (let y = 0; y < ny; y++) {
        const idx = y * nx + x;
        colRe[y] = re[idx];
        colIm[y] = im[idx];
      }
      fft1d(colRe, colIm, invert);
      for (let y = 0; y < ny; y++) {
        const idx = y * nx + x;
        re[idx] = colRe[y];
        im[idx] = colIm[y];
      }
    }
  }

  // Chang (1975) normalized Double-Gaussian PSF (DOI: 10.1116/1.568515)
  function psfRadialDoubleGaussian(rNm, psf) {
    const a2 = psf.alpha_nm * psf.alpha_nm;
    const b2 = psf.beta_nm * psf.beta_nm;
    const norm = 1.0 / (Math.PI * (1.0 + psf.eta));
    const r2 = rNm * rNm;
    return norm * (Math.exp(-r2 / a2) / a2 + (psf.eta * Math.exp(-r2 / b2)) / b2);
  }

  function cellErf1D(centerNm, halfNm, sigmaNm) {
    return 0.5 * (erf((centerNm + halfNm) / sigmaNm) - erf((centerNm - halfNm) / sigmaNm));
  }

  const _openOpCache = new Map();
  function getOpenOperator(ny, nx, dxNm, psf) {
    const key = `${ny}x${nx}@${dxNm}:${psf.alpha_nm}:${psf.beta_nm}:${psf.eta}:cellint`;
    let op = _openOpCache.get(key);
    if (op) return op;

    const ry = ny - 1;
    const rx = nx - 1;
    const fy = nextPow2(ny + ry);
    const fx = nextPow2(nx + rx);
    const kRe = new Float64Array(fy * fx);
    const kIm = new Float64Array(fy * fx);
    const half = 0.5 * dxNm;
    const wA = 1.0 / (1.0 + psf.eta);
    const wB = psf.eta / (1.0 + psf.eta);

    const exA = new Float64Array(2 * rx + 1);
    const exB = new Float64Array(2 * rx + 1);
    for (let dx = -rx; dx <= rx; dx++) {
      const xNm = dx * dxNm;
      exA[dx + rx] = cellErf1D(xNm, half, psf.alpha_nm);
      exB[dx + rx] = cellErf1D(xNm, half, psf.beta_nm);
    }
    const eyA = new Float64Array(2 * ry + 1);
    const eyB = new Float64Array(2 * ry + 1);
    for (let dy = -ry; dy <= ry; dy++) {
      const yNm = dy * dxNm;
      eyA[dy + ry] = cellErf1D(yNm, half, psf.alpha_nm);
      eyB[dy + ry] = cellErf1D(yNm, half, psf.beta_nm);
    }

    for (let dy = -ry; dy <= ry; dy++) {
      const wrY = dy >= 0 ? dy : fy + dy;
      const ya = eyA[dy + ry];
      const yb = eyB[dy + ry];
      const rowOff = wrY * fx;
      for (let dx = -rx; dx <= rx; dx++) {
        const wrX = dx >= 0 ? dx : fx + dx;
        kRe[rowOff + wrX] = wA * ya * exA[dx + rx] + wB * yb * exB[dx + rx];
      }
    }
    fft2d(kRe, kIm, fy, fx, false);

    op = {
      ny,
      nx,
      fy,
      fx,
      kRe,
      kIm,
      forward(doseFlat) {
        const dRe = new Float64Array(fy * fx);
        const dIm = new Float64Array(fy * fx);
        for (let y = 0; y < ny; y++) {
          const sOff = y * nx;
          const dOff = y * fx;
          for (let x = 0; x < nx; x++) dRe[dOff + x] = doseFlat[sOff + x];
        }
        fft2d(dRe, dIm, fy, fx, false);
        for (let i = 0; i < fy * fx; i++) {
          const ar = dRe[i], ai = dIm[i];
          const br = kRe[i], bi = kIm[i];
          dRe[i] = ar * br - ai * bi;
          dIm[i] = ar * bi + ai * br;
        }
        fft2d(dRe, dIm, fy, fx, true);
        const out = new Float64Array(ny * nx);
        for (let y = 0; y < ny; y++) {
          const sOff = y * fx;
          const dOff = y * nx;
          for (let x = 0; x < nx; x++) out[dOff + x] = dRe[sOff + x];
        }
        return out;
      },
    };
    if (_openOpCache.size > 16) {
      const firstKey = _openOpCache.keys().next().value;
      _openOpCache.delete(firstKey);
    }
    _openOpCache.set(key, op);
    return op;
  }

  function buildPeriodicKernelSpectrum(ny, nx, dxNm, psf) {
    const kRe = new Float64Array(ny * nx);
    const kIm = new Float64Array(ny * nx);
    const hy = Math.floor(ny / 2);
    const hx = Math.floor(nx / 2);
    const half = 0.5 * dxNm;
    const wA = 1.0 / (1.0 + psf.eta);
    const wB = psf.eta / (1.0 + psf.eta);

    const exA = new Float64Array(nx);
    const exB = new Float64Array(nx);
    for (let x = 0; x < nx; x++) {
      const xNm = (x <= hx ? x : x - nx) * dxNm;
      exA[x] = cellErf1D(xNm, half, psf.alpha_nm);
      exB[x] = cellErf1D(xNm, half, psf.beta_nm);
    }
    const eyA = new Float64Array(ny);
    const eyB = new Float64Array(ny);
    for (let y = 0; y < ny; y++) {
      const yNm = (y <= hy ? y : y - ny) * dxNm;
      eyA[y] = cellErf1D(yNm, half, psf.alpha_nm);
      eyB[y] = cellErf1D(yNm, half, psf.beta_nm);
    }

    let sum = 0.0;
    for (let y = 0; y < ny; y++) {
      const ya = eyA[y];
      const yb = eyB[y];
      const off = y * nx;
      for (let x = 0; x < nx; x++) {
        const v = wA * ya * exA[x] + wB * yb * exB[x];
        kRe[off + x] = v;
        sum += v;
      }
    }
    if (sum > 1.0) {
      for (let i = 0; i < kRe.length; i++) kRe[i] /= sum;
    }
    fft2d(kRe, kIm, ny, nx, false);
    return { kRe, kIm };
  }

  function computeMacroEnergy(ny, nx, dxNm, macroPads, psf) {
    if (!macroPads || macroPads.length === 0) return null;
    const xCoords = new Float64Array(nx);
    const yCoords = new Float64Array(ny);
    const cx = (nx - 1) * 0.5;
    const cy = (ny - 1) * 0.5;
    for (let i = 0; i < nx; i++) xCoords[i] = (i - cx) * dxNm;
    for (let j = 0; j < ny; j++) yCoords[j] = (j - cy) * dxNm;

    const out = new Float64Array(ny * nx);
    const wA = 1.0 / (1.0 + psf.eta);
    const wB = psf.eta / (1.0 + psf.eta);

    for (const pad of macroPads) {
      const x0 = pad[0], x1 = pad[1], y0 = pad[2], y1 = pad[3], dose = pad[4] ?? 1.0;
      const fxA = new Float64Array(nx);
      const fxB = new Float64Array(nx);
      for (let i = 0; i < nx; i++) {
        const xv = xCoords[i];
        fxA[i] = 0.5 * (erf((xv - x0) / psf.alpha_nm) - erf((xv - x1) / psf.alpha_nm));
        fxB[i] = 0.5 * (erf((xv - x0) / psf.beta_nm) - erf((xv - x1) / psf.beta_nm));
      }
      for (let j = 0; j < ny; j++) {
        const yv = yCoords[j];
        const fyA = 0.5 * (erf((yv - y0) / psf.alpha_nm) - erf((yv - y1) / psf.alpha_nm));
        const fyB = 0.5 * (erf((yv - y0) / psf.beta_nm) - erf((yv - y1) / psf.beta_nm));
        const off = j * nx;
        for (let i = 0; i < nx; i++) {
          out[off + i] += dose * (wA * fxA[i] * fyA + wB * fxB[i] * fyB);
        }
      }
    }
    return out;
  }

  // Bit-deterministic fixed-point alternating Horizontal + Vertical Manhattan coalescer
  function mergeCoalescedRectsFixedPoint(rects) {
    if (!rects || rects.length <= 1) {
      return rects ? rects.map((r) => ({ ...r })) : [];
    }
    let cur = rects.map((r) => ({ ...r }));
    for (let pass = 0; pass < 8; pass++) {
      const prevLen = cur.length;

      // Pass A: Horizontal merge of equal-level adjacent boxes sharing [y0, y1)
      cur.sort((a, b) => a.lv - b.lv || a.y0 - b.y0 || a.y1 - b.y1 || a.x0 - b.x0 || a.x1 - b.x1);
      const afterH = [];
      for (const r of cur) {
        const last = afterH[afterH.length - 1];
        if (last && last.lv === r.lv && last.y0 === r.y0 && last.y1 === r.y1 && last.x1 === r.x0) {
          last.x1 = r.x1;
        } else {
          afterH.push({ ...r });
        }
      }

      // Pass B: Vertical merge of equal-level adjacent boxes sharing [x0, x1)
      afterH.sort((a, b) => a.lv - b.lv || a.x0 - b.x0 || a.x1 - b.x1 || a.y0 - b.y0 || a.y1 - b.y1);
      const afterV = [];
      for (const r of afterH) {
        const last = afterV[afterV.length - 1];
        if (last && last.lv === r.lv && last.x0 === r.x0 && last.x1 === r.x1 && last.y1 === r.y0) {
          last.y1 = r.y1;
        } else {
          afterV.push({ ...r });
        }
      }

      cur = afterV;
      if (cur.length === prevLen) break;
    }

    // Canonical output ordering: top-to-bottom, left-to-right, level
    cur.sort((a, b) => a.y0 - b.y0 || a.x0 - b.x0 || a.y1 - b.y1 || a.x1 - b.x1 || a.lv - b.lv);
    return cur;
  }

  function extractExactManhattanRects(maskFlat, ny, nx) {
    const rowRuns = [];
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      let x = 0;
      while (x < nx) {
        if (maskFlat[off + x] <= 0.5) {
          x++;
          continue;
        }
        let x1 = x + 1;
        while (x1 < nx && maskFlat[off + x1] > 0.5) x1++;
        rowRuns.push({ y0: y, y1: y + 1, x0: x, x1, lv: 1, dose: 1.0 });
        x = x1;
      }
    }
    return mergeCoalescedRectsFixedPoint(rowRuns);
  }

  function computeDoseStats(rawUnclipped, maskFlat, writtenDose, loActive, doseMax) {
    let activeCnt = 0;
    let negCnt = 0;
    let satCnt = 0;
    let rawMin = Infinity;
    let rawMax = -Infinity;
    let minActiveDose = Infinity;
    let maxActiveDose = 0.0;

    for (let i = 0; i < maskFlat.length; i++) {
      if (maskFlat[i] > 0.5) {
        activeCnt++;
        const rv = rawUnclipped[i];
        if (rv < rawMin) rawMin = rv;
        if (rv > rawMax) rawMax = rv;
        if (rv < 0.0 - 1e-12) negCnt++;
        if (rv > doseMax + 1e-12) satCnt++;
      }
      const wv = writtenDose[i];
      if (wv > 1e-9) {
        if (wv < minActiveDose) minActiveDose = wv;
        if (wv > maxActiveDose) maxActiveDose = wv;
      }
    }
    if (activeCnt === 0) {
      return {
        rawMin: 0.0,
        rawMax: 0.0,
        negClipPct: 0.0,
        satClipPct: 0.0,
        minActiveDose: 0.0,
        maxActiveDose: 0.0,
        loActive,
      };
    }
    return {
      rawMin: Number(rawMin.toFixed(4)),
      rawMax: Number(rawMax.toFixed(4)),
      negClipPct: Number(((100.0 * negCnt) / activeCnt).toFixed(2)),
      satClipPct: Number(((100.0 * satCnt) / activeCnt).toFixed(2)),
      minActiveDose: minActiveDose < Infinity ? Number(minActiveDose.toFixed(4)) : 0.0,
      maxActiveDose: Number(maxActiveDose.toFixed(4)),
      loActive: Number(loActive.toFixed(4)),
    };
  }

  // Deterministic lowest-index tie-broken DAC quantizer + fixed-point Manhattan coalescer
  function quantizeAndCoalesce(contDose, maskFlat, ny, nx, doseMax, doseLevels, doseMinOverride, rawUnclipped) {
    const minReq = typeof doseMinOverride === "number" && doseMinOverride > 0 ? doseMinOverride : 0.0;
    const lo = Math.max(minReq, doseMax / doseLevels);
    const nLvls = Math.max(1, Math.round(doseLevels));
    const step = nLvls > 1 ? (doseMax - lo) / (nLvls - 1) : 0.0;
    const qDose = new Float64Array(ny * nx);
    const levelIdx = new Int32Array(ny * nx);

    for (let i = 0; i < ny * nx; i++) {
      if (maskFlat[i] <= 0.5) continue;
      const v = Math.min(doseMax, Math.max(lo, contDose[i]));
      let idx = 0;
      if (step > 0) {
        // Subtract 1e-12 before floor(u + 0.5) so exact half-way ties deterministically pick lower index
        const u = (v - lo) / step;
        idx = Math.floor(u + 0.5 - 1e-12);
      }
      const clampedIdx = Math.max(0, Math.min(nLvls - 1, idx));
      qDose[i] = lo + clampedIdx * step;
      levelIdx[i] = clampedIdx + 1;
    }

    const rawRects = [];
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      let x = 0;
      while (x < nx) {
        const lv = levelIdx[off + x];
        if (lv === 0) {
          x++;
          continue;
        }
        let x1 = x + 1;
        while (x1 < nx && levelIdx[off + x1] === lv) x1++;
        rawRects.push({ y0: y, y1: y + 1, x0: x, x1, lv, dose: lo + (lv - 1) * step });
        x = x1;
      }
    }

    const coalesced = mergeCoalescedRectsFixedPoint(rawRects);
    const stats = computeDoseStats(rawUnclipped || contDose, maskFlat, qDose, lo, doseMax);
    return { qDose, rawCount: rawRects.length, coalescedRects: coalesced, doseStats: stats };
  }

  function gaussianBlur2D(field, ny, nx, sigmaPx, openPad) {
    if (sigmaPx <= 0.05) return Float64Array.from(field);
    const rad = Math.max(1, Math.min(Math.max(ny, nx), Math.ceil(3.5 * sigmaPx)));
    const ker = new Float64Array(2 * rad + 1);
    let kSum = 0.0;
    const inv2s2 = 0.5 / (sigmaPx * sigmaPx);
    for (let k = -rad; k <= rad; k++) {
      const w = Math.exp(-k * k * inv2s2);
      ker[k + rad] = w;
      kSum += w;
    }
    for (let i = 0; i < ker.length; i++) ker[i] /= kSum;

    const tmp = new Float64Array(ny * nx);
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      for (let x = 0; x < nx; x++) {
        let acc = 0.0;
        for (let k = -rad; k <= rad; k++) {
          const xx = x + k;
          if (openPad) {
            if (xx >= 0 && xx < nx) acc += field[off + xx] * ker[k + rad];
          } else {
            acc += field[off + Math.max(0, Math.min(nx - 1, xx))] * ker[k + rad];
          }
        }
        tmp[off + x] = acc;
      }
    }
    const out = new Float64Array(ny * nx);
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        let acc = 0.0;
        for (let k = -rad; k <= rad; k++) {
          const yy = y + k;
          if (openPad) {
            if (yy >= 0 && yy < ny) acc += tmp[yy * nx + x] * ker[k + rad];
          } else {
            acc += tmp[Math.max(0, Math.min(ny - 1, yy)) * nx + x] * ker[k + rad];
          }
        }
        out[y * nx + x] = acc;
      }
    }
    return out;
  }

  // 1. Uncorrected Uniform Base-Dose Exposure (D = 1.0)
  function solveUncorrected(target, ny, nx, doseMax, doseLevels, opts) {
    const t0 = performance.now();
    const dMin = opts && typeof opts.doseMin === "number" ? opts.doseMin : 0.0;
    const res = quantizeAndCoalesce(target, target, ny, nx, doseMax, doseLevels, dMin, target);
    return { ...res, runtimeMs: performance.now() - t0 };
  }

  // 2 & 3. Fourier Deconvolution PEC (looninho/pecebl + Chow 1983 / Eisenmann 1993 PROXECCO)
  function solvePeceblWiener(target, ny, nx, dxNm, psf, eTh, doseMax, doseLevels, openBoundary, extEnergy, opts) {
    const t0 = performance.now();
    const regEps = opts && typeof opts.wienerEps === "number" ? Math.max(1e-4, opts.wienerEps) : 0.025;
    const dMin = opts && typeof opts.doseMin === "number" ? opts.doseMin : 0.0;
    const goal = new Float64Array(ny * nx);
    for (let i = 0; i < ny * nx; i++) {
      if (target[i] > 0.5) {
        const ext = openBoundary && extEnergy ? extEnergy[i] : 0.0;
        goal[i] = Math.max(0.0, 2.0 * (eTh - ext));
      }
    }

    const rawUnclipped = new Float64Array(ny * nx);
    const cont = new Float64Array(ny * nx);
    if (!openBoundary) {
      const { kRe, kIm } = buildPeriodicKernelSpectrum(ny, nx, dxNm, psf);
      const gRe = Float64Array.from(goal);
      const gIm = new Float64Array(ny * nx);
      fft2d(gRe, gIm, ny, nx, false);
      for (let i = 0; i < ny * nx; i++) {
        const kr = kRe[i], ki = kIm[i];
        const denom = kr * kr + ki * ki + regEps;
        const gr = gRe[i], gi = gIm[i];
        gRe[i] = (kr * gr + ki * gi) / denom;
        gIm[i] = (kr * gi - ki * gr) / denom;
      }
      fft2d(gRe, gIm, ny, nx, true);
      for (let i = 0; i < ny * nx; i++) {
        rawUnclipped[i] = gRe[i];
        cont[i] = target[i] > 0.5 ? Math.max(dMin, Math.min(doseMax, gRe[i])) : 0.0;
      }
    } else {
      const py = nextPow2(2 * ny);
      const px = nextPow2(2 * nx);
      const { kRe, kIm } = buildPeriodicKernelSpectrum(py, px, dxNm, psf);
      const gRe = new Float64Array(py * px);
      const gIm = new Float64Array(py * px);
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) gRe[y * px + x] = goal[y * nx + x];
      }
      fft2d(gRe, gIm, py, px, false);
      for (let i = 0; i < py * px; i++) {
        const kr = kRe[i], ki = kIm[i];
        const denom = kr * kr + ki * ki + regEps;
        const gr = gRe[i], gi = gIm[i];
        gRe[i] = (kr * gr + ki * gi) / denom;
        gIm[i] = (kr * gi - ki * gr) / denom;
      }
      fft2d(gRe, gIm, py, px, true);
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const idx = y * nx + x;
          const rv = gRe[y * px + x];
          rawUnclipped[idx] = rv;
          cont[idx] = target[idx] > 0.5 ? Math.max(dMin, Math.min(doseMax, rv)) : 0.0;
        }
      }
    }

    const res = quantizeAndCoalesce(cont, target, ny, nx, doseMax, doseLevels, dMin, rawUnclipped);
    return { ...res, runtimeMs: performance.now() - t0 };
  }

  // 4. Faithful Clean-Room `nicholgroup/urpec` (`urpec_v4.m` + `fracturePoly.m` / `DIVIDEXY.m`)
  function solveUrpecRichardson(target, ny, nx, dxNm, psf, eTh, doseMax, doseLevels, extEnergy, opts) {
    const t0 = performance.now();
    const op = getOpenOperator(ny, nx, dxNm, psf);
    const dClear = 2.0 * eTh;
    const dose = new Float64Array(ny * nx);
    for (let i = 0; i < ny * nx; i++) {
      if (target[i] > 0.5) dose[i] = dClear;
    }

    const nIters = opts && typeof opts.urpecIters === "number" ? Math.max(1, Math.round(opts.urpecIters)) : 6;
    const gain = opts && typeof opts.urpecGain === "number" ? opts.urpecGain : 1.2;
    for (let it = 0; it < nIters; it++) {
      const eCur = op.forward(dose);
      for (let i = 0; i < ny * nx; i++) {
        if (target[i] > 0.5) {
          const ext = extEnergy ? extEnergy[i] : 0.0;
          dose[i] = dose[i] + gain * (dClear - (eCur[i] + ext));
        }
      }
    }

    const dMinOpt = opts && typeof opts.doseMin === "number" ? opts.doseMin : 0.0;
    const nUrpecLevels = opts && typeof opts.urpecLevels === "number" ? Math.max(2, Math.round(opts.urpecLevels)) : 15;
    const dMinUrpec = Math.min(doseMax, Math.max(dMinOpt, 1.0 * dClear));
    const dMaxUrpec = Math.max(dMinUrpec, Math.min(doseMax, 2.0 * dClear));
    const dVals = new Float64Array(nUrpecLevels);
    const dDose = nUrpecLevels > 1 ? (dMaxUrpec - dMinUrpec) / (nUrpecLevels - 1) : 0.08;
    for (let k = 0; k < nUrpecLevels; k++) dVals[k] = dMinUrpec + k * dDose;

    const baseRects = extractExactManhattanRects(target, ny, nx);
    const fracNum = 4;
    const minSizePx = Math.max(1, Math.round(10.0 / Math.max(dxNm, 0.5)));
    const maxSplitIter = 10;
    const stack = baseRects
      .slice()
      .reverse()
      .map((r) => ({ y0: r.y0, y1: r.y1, x0: r.x0, x1: r.x1, depth: 0 }));
    const leafPolys = [];

    while (stack.length > 0) {
      const box = stack.pop();
      const wPx = box.x1 - box.x0;
      const hPx = box.y1 - box.y0;

      let xdiff = 0.0;
      for (let y = box.y0; y < box.y1; y++) {
        let rMin = Infinity, rMax = -Infinity;
        const off = y * nx;
        for (let x = box.x0; x < box.x1; x++) {
          const v = dose[off + x];
          if (v > 0) {
            if (v < rMin) rMin = v;
            if (v > rMax) rMax = v;
          }
        }
        if (rMax > rMin && rMax - rMin > xdiff) xdiff = rMax - rMin;
      }

      let ydiff = 0.0;
      for (let x = box.x0; x < box.x1; x++) {
        let cMin = Infinity, cMax = -Infinity;
        for (let y = box.y0; y < box.y1; y++) {
          const v = dose[y * nx + x];
          if (v > 0) {
            if (v < cMin) cMin = v;
            if (v > cMax) cMax = v;
          }
        }
        if (cMax > cMin && cMax - cMin > ydiff) ydiff = cMax - cMin;
      }

      const splitX = box.depth < maxSplitIter && xdiff > dDose && wPx / fracNum > minSizePx;
      const splitY = box.depth < maxSplitIter && ydiff > dDose && hPx / fracNum > minSizePx;

      if (!splitX && !splitY) {
        leafPolys.push(box);
      } else {
        const nxDiv = splitX ? fracNum : 1;
        const nyDiv = splitY ? fracNum : 1;
        const children = [];
        for (let iy = 0; iy < nyDiv; iy++) {
          const sy0 = box.y0 + Math.floor((iy * hPx) / nyDiv + 0.5);
          const sy1 = box.y0 + Math.floor(((iy + 1) * hPx) / nyDiv + 0.5);
          if (sy1 <= sy0) continue;
          for (let ix = 0; ix < nxDiv; ix++) {
            const sx0 = box.x0 + Math.floor((ix * wPx) / nxDiv + 0.5);
            const sx1 = box.x0 + Math.floor(((ix + 1) * wPx) / nxDiv + 0.5);
            if (sx1 <= sx0) continue;
            children.push({ y0: sy0, y1: sy1, x0: sx0, x1: sx1, depth: box.depth + 1 });
          }
        }
        for (let k = children.length - 1; k >= 0; k--) stack.push(children[k]);
      }
    }

    const dMin = opts && typeof opts.doseMin === "number" ? opts.doseMin : 0.0;
    const lo64 = Math.max(dMin, doseMax / doseLevels);
    const nLvls = Math.max(1, Math.round(doseLevels));
    const step64 = nLvls > 1 ? (doseMax - lo64) / (nLvls - 1) : 0.0;
    const qDose = new Float64Array(ny * nx);
    const leafRects = [];

    for (const p of leafPolys) {
      let sum = 0.0, cnt = 0;
      for (let y = p.y0; y < p.y1; y++) {
        const off = y * nx;
        for (let x = p.x0; x < p.x1; x++) {
          if (dose[off + x] > 0) {
            sum += dose[off + x];
            cnt++;
          }
        }
      }
      const meanD = cnt > 0 ? sum / cnt : dMinUrpec;
      let bestK = 0, bestDist = Infinity;
      for (let k = 0; k < nUrpecLevels; k++) {
        const dist = Math.abs(dVals[k] - meanD);
        if (dist < bestDist - 1e-12) {
          bestDist = dist;
          bestK = k;
        }
      }
      const snapped = dVals[bestK];
      const idx64 =
        step64 > 0 ? Math.max(0, Math.min(nLvls - 1, Math.floor((snapped - lo64) / step64 + 0.5 - 1e-12))) : 0;
      const finalDose = lo64 + idx64 * step64;
      for (let y = p.y0; y < p.y1; y++) {
        const off = y * nx;
        for (let x = p.x0; x < p.x1; x++) {
          if (target[off + x] > 0.5) qDose[off + x] = finalDose;
        }
      }
      leafRects.push({ y0: p.y0, y1: p.y1, x0: p.x0, x1: p.x1, lv: idx64 + 1, dose: finalDose });
    }

    const coalesced = mergeCoalescedRectsFixedPoint(leafRects);
    const doseStats = computeDoseStats(dose, target, qDose, dMinUrpec, dMaxUrpec);
    return {
      qDose,
      rawCount: leafRects.length,
      coalescedRects: coalesced,
      doseStats,
      runtimeMs: performance.now() - t0,
    };
  }

  // 5. Mihir Parikh (1978/1979) `SPECTRE` + Kratschmer (1981) Edge/Interior Sub-Shape Equalization
  function solveParikhSubshape(target, ny, nx, dxNm, psf, eTh, doseMax, doseLevels, extEnergy, opts) {
    const t0 = performance.now();
    const op = getOpenOperator(ny, nx, dxNm, psf);
    const sigmaAlphaPx = psf.alpha_nm / (Math.SQRT2 * dxNm);
    const fwdShape = gaussianBlur2D(target, ny, nx, sigmaAlphaPx, true);

    const baseRects = extractExactManhattanRects(target, ny, nx);
    const esNm = opts && typeof opts.parikhEdgeNm === "number" ? opts.parikhEdgeNm : 10.0;
    const mbNm = opts && typeof opts.parikhBlockNm === "number" ? opts.parikhBlockNm : 40.0;
    const nIters = opts && typeof opts.parikhIters === "number" ? Math.max(1, Math.round(opts.parikhIters)) : 10;
    const dMin = opts && typeof opts.doseMin === "number" ? opts.doseMin : 0.0;

    const es = Math.max(1, Math.round(esNm / dxNm));
    const mb = Math.max(2 * es, Math.round(mbNm / dxNm));
    const subRects = [];

    const tileRegion = (y0, y1, x0, x1) => {
      for (let ys = y0; ys < y1; ys += mb) {
        const ye = Math.min(y1, ys + mb);
        for (let xs = x0; xs < x1; xs += mb) {
          const xe = Math.min(x1, xs + mb);
          subRects.push({ y0: ys, y1: ye, x0: xs, x1: xe });
        }
      }
    };

    for (const r of baseRects) {
      const h = r.y1 - r.y0, w = r.x1 - r.x0;
      if (h > 2 * es && w > 2 * es) {
        tileRegion(r.y0, r.y0 + es, r.x0, r.x1);
        tileRegion(r.y1 - es, r.y1, r.x0, r.x1);
        tileRegion(r.y0 + es, r.y1 - es, r.x0, r.x0 + es);
        tileRegion(r.y0 + es, r.y1 - es, r.x1 - es, r.x1);
        tileRegion(r.y0 + es, r.y1 - es, r.x0 + es, r.x1 - es);
      } else {
        tileRegion(r.y0, r.y1, r.x0, r.x1);
      }
    }

    const lo = Math.max(dMin, doseMax / doseLevels);
    const blocks = [];
    for (const sr of subRects) {
      let refSum = 0.0, extSum = 0.0, cnt = 0;
      for (let y = sr.y0; y < sr.y1; y++) {
        const off = y * nx;
        for (let x = sr.x0; x < sr.x1; x++) {
          refSum += 2.0 * eTh * fwdShape[off + x];
          if (extEnergy) extSum += extEnergy[off + x];
          cnt++;
        }
      }
      if (cnt > 0) {
        const meanRef = refSum / cnt;
        const meanExt = extSum / cnt;
        const cleanGoal = Math.max(
          0.0,
          extEnergy ? 2.0 * (eTh - meanExt) * (meanRef / Math.max(2.0 * eTh, 1e-6)) : meanRef
        );
        blocks.push({
          ...sr,
          cnt,
          goal: cleanGoal,
          unclippedDose: cleanGoal * (1.0 + 0.35 * psf.eta),
          dose: Math.min(doseMax, Math.max(lo, cleanGoal * (1.0 + 0.35 * psf.eta))),
        });
      }
    }

    const doseField = new Float64Array(ny * nx);
    const rawUnclipped = new Float64Array(ny * nx);
    for (let it = 0; it < nIters; it++) {
      doseField.fill(0.0);
      for (const b of blocks) {
        for (let y = b.y0; y < b.y1; y++) {
          const off = y * nx;
          for (let x = b.x0; x < b.x1; x++) doseField[off + x] = b.dose;
        }
      }
      const eCur = op.forward(doseField);
      let maxErr = 0.0;
      for (const b of blocks) {
        let eSum = 0.0;
        for (let y = b.y0; y < b.y1; y++) {
          const off = y * nx;
          for (let x = b.x0; x < b.x1; x++) eSum += eCur[off + x];
        }
        const err = b.goal - eSum / b.cnt;
        if (Math.abs(err) > maxErr) maxErr = Math.abs(err);
        b.unclippedDose = b.dose + 1.28 * err;
        b.dose = Math.max(lo, Math.min(doseMax, b.unclippedDose));
      }
      if (maxErr < 1e-4) break;
    }

    doseField.fill(0.0);
    rawUnclipped.fill(0.0);
    for (const b of blocks) {
      for (let y = b.y0; y < b.y1; y++) {
        const off = y * nx;
        for (let x = b.x0; x < b.x1; x++) {
          doseField[off + x] = b.dose;
          rawUnclipped[off + x] = b.unclippedDose;
        }
      }
    }
    const res = quantizeAndCoalesce(doseField, target, ny, nx, doseMax, doseLevels, dMin, rawUnclipped);
    return { ...res, runtimeMs: performance.now() - t0 };
  }

  // 6. Yao et al. (2023) `PESA` — Pure Binary Pattern Edge Shape Adjustment (D in {0, 1.0})
  function solveYaoPesaBinary(target, ny, nx, dxNm, psf, eTh, doseMax, doseLevels, extEnergy, opts) {
    const t0 = performance.now();
    const op = getOpenOperator(ny, nx, dxNm, psf);
    const nTot = ny * nx;
    const maxIters = opts && typeof opts.pesaIters === "number" ? Math.max(1, Math.round(opts.pesaIters)) : 20;
    const maxShift = Math.max(4, Math.round(50.0 / Math.max(dxNm, 1.0)));

    const edges = [];
    for (let y = 1; y < ny - 1; y++) {
      const off = y * nx;
      for (let x = 1; x < nx - 1; x++) {
        if (target[off + x] <= 0.5) continue;
        if (target[(y + 1) * nx + x] <= 0.5) edges.push({ x, y, nx: 0, ny: 1, delta: 0 });
        if (target[(y - 1) * nx + x] <= 0.5) edges.push({ x, y, nx: 0, ny: -1, delta: 0 });
        if (target[off + x + 1] <= 0.5) edges.push({ x, y, nx: 1, ny: 0, delta: 0 });
        if (target[off + x - 1] <= 0.5) edges.push({ x, y, nx: -1, ny: 0, delta: 0 });
      }
    }

    const workMask = Float64Array.from(target);
    let bestMask = Float64Array.from(target);
    let bestMse = Infinity;

    for (let it = 0; it < maxIters; it++) {
      const eCur = op.forward(workMask);
      if (extEnergy) {
        for (let i = 0; i < nTot; i++) eCur[i] += extEnergy[i];
      }

      let xorErr = 0;
      for (let i = 0; i < nTot; i++) {
        const dev = eCur[i] >= eTh ? 1 : 0;
        const tgt = target[i] > 0.5 ? 1 : 0;
        if (dev !== tgt) xorErr++;
      }
      const mse = xorErr / nTot;

      if (mse < bestMse) {
        bestMse = mse;
        bestMask = Float64Array.from(workMask);
      } else if (it > 1 && mse > bestMse) {
        break;
      }
      if (xorErr === 0) break;

      let changed = false;
      for (let k = 0; k < edges.length; k++) {
        const e = edges[k];
        const outIdx = (e.y + e.ny) * nx + (e.x + e.nx);
        const inIdx = e.y * nx + e.x;
        if (eCur[outIdx] >= eTh && e.delta < maxShift) {
          e.delta += 1;
          changed = true;
        } else if (eCur[inIdx] < eTh && e.delta > -maxShift) {
          e.delta -= 1;
          changed = true;
        }
      }
      if (!changed) break;

      workMask.set(target);
      for (let k = 0; k < edges.length; k++) {
        const e = edges[k];
        if (e.delta < 0) {
          const growSteps = -e.delta;
          for (let s = 1; s <= growSteps; s++) {
            const gx = e.x + s * e.nx;
            const gy = e.y + s * e.ny;
            if (gx <= 0 || gx >= nx - 1 || gy <= 0 || gy >= ny - 1) break;
            const lookX = gx + e.nx, lookY = gy + e.ny;
            if (lookX >= 0 && lookX < nx && lookY >= 0 && lookY < ny && target[lookY * nx + lookX] > 0.5) break;
            workMask[gy * nx + gx] = 1.0;
          }
        }
      }
      for (let k = 0; k < edges.length; k++) {
        const e = edges[k];
        if (e.delta > 0) {
          for (let s = 0; s < e.delta; s++) {
            const sx = e.x - s * e.nx;
            const sy = e.y - s * e.ny;
            if (sx < 0 || sx >= nx || sy < 0 || sy >= ny) break;
            const backX = sx - e.nx, backY = sy - e.ny;
            if (backX < 0 || backX >= nx || backY < 0 || backY >= ny || target[backY * nx + backX] <= 0.5) break;
            workMask[sy * nx + sx] = 0.0;
          }
        }
      }
    }

    // Strict binary D in {0, 1.0} without DAC rounding bias
    const lo = doseMax / doseLevels;
    const nLvls = Math.max(1, Math.round(doseLevels));
    const step = nLvls > 1 ? (doseMax - lo) / (nLvls - 1) : 0.0;
    const binLv = step > 0 ? Math.max(1, Math.min(nLvls, Math.floor((1.0 - lo) / step + 0.5 - 1e-12) + 1)) : 1;

    const rawRuns = [];
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      let x = 0;
      while (x < nx) {
        if (bestMask[off + x] <= 0.5) {
          x++;
          continue;
        }
        let x1 = x + 1;
        while (x1 < nx && bestMask[off + x1] > 0.5) x1++;
        rawRuns.push({ y0: y, y1: y + 1, x0: x, x1, lv: binLv, dose: 1.0 });
        x = x1;
      }
    }
    const coalesced = mergeCoalescedRectsFixedPoint(rawRuns);
    const doseStats = computeDoseStats(bestMask, bestMask, bestMask, 1.0, 1.0);
    return {
      qDose: bestMask,
      rawCount: rawRuns.length,
      coalescedRects: coalesced,
      doseStats,
      runtimeMs: performance.now() - t0,
    };
  }

  // 3D 5-Slice Thick-Resist Exponential Dill-Mack Dissolution & Beam-Blur Effective Bottom Field
  function getMackParams(beamKv, resistThicknessNm, mackOpts) {
    const is100 = beamKv >= 70;
    const refThicknessNm = is100 ? 300.0 : 200.0;
    const hNm = resistThicknessNm || refThicknessNm;
    const nSlices = 5;
    const spotSigma = is100 ? 2.2 : 2.5;
    const diffSigma = 1.8;
    const hRatio = Math.max(hNm, 1.0) / Math.max(refThicknessNm, 1.0);
    const depthSpread = (is100 ? 3.2 : 8.0) * Math.pow(hRatio, 1.5);
    const gamma =
      mackOpts && typeof mackOpts.gamma === "number" && mackOpts.gamma > 1.2
        ? mackOpts.gamma
        : is100
          ? 8.0
          : 7.5;
    const rMax =
      mackOpts && typeof mackOpts.rMax === "number" && mackOpts.rMax > 0.5 ? mackOpts.rMax : 25.0;
    const rMin =
      mackOpts && typeof mackOpts.rMin === "number" && mackOpts.rMin >= 0.0 ? mackOpts.rMin : 0.03;
    return { nSlices, spotSigma, diffSigma, depthSpread, gamma, rMax, rMin, mTh: 0.5, is100, hNm, refThicknessNm };
  }

  function evaluate3dMackBottomField(openEnergy, ny, nx, dxNm, eTh, resistThicknessNm, beamKv, mackOpts) {
    const mp = getMackParams(beamKv, resistThicknessNm, mackOpts);
    const latDiffPx = (mp.is100 ? 1.1 : 1.2) / dxNm;
    const mTh = Math.min(0.95, Math.max(0.05, mp.mTh));
    const eThSafe = Math.max(eTh, 1e-9);
    const cDill = -Math.log(mTh) / eThSafe;
    const mConvTh = 1.0 - mTh;
    const aMack = ((mp.gamma + 1.0) / Math.max(mp.gamma - 1.0, 1e-6)) * Math.pow(mConvTh, mp.gamma);

    // Strictly bounded [0, 1] exponential Dill-Mack soluble resist fraction
    const mackSoluble = (eVal) => {
      const mInhib = Math.exp(-cDill * Math.max(eVal, 0.0));
      const mConv = Math.min(1.0, Math.max(0.0, 1.0 - mInhib));
      const u = Math.pow(mConv, mp.gamma);
      return Math.min(1.0, Math.max(0.0, ((aMack + 1.0) * u) / (aMack + u + 1e-30)));
    };

    const rRef = mp.rMin + (mp.rMax - mp.rMin) * mackSoluble(eThSafe);
    const tDev = mp.hNm / Math.max(rRef, 1e-12);
    const dz = mp.hNm / mp.nSlices;
    const sigBase2 = mp.spotSigma * mp.spotSigma + mp.diffSigma * mp.diffSigma;
    const tClear = new Float64Array(ny * nx);

    for (let s = 0; s < mp.nSlices; s++) {
      const zFrac = (s + 0.5) / mp.nSlices;
      const sigZNm = Math.sqrt(sigBase2 + mp.depthSpread * mp.depthSpread * Math.pow(zFrac, 3));
      const eSlice = gaussianBlur2D(openEnergy, ny, nx, sigZNm / dxNm, false);
      let mSol = new Float64Array(ny * nx);
      for (let i = 0; i < ny * nx; i++) mSol[i] = mackSoluble(eSlice[i]);
      if (latDiffPx > 0.05) mSol = gaussianBlur2D(mSol, ny, nx, latDiffPx, false);
      for (let i = 0; i < ny * nx; i++) {
        const rate = mp.rMin + (mp.rMax - mp.rMin) * mSol[i];
        tClear[i] += dz / Math.max(rate, 1e-9);
      }
    }

    const effExp = Math.max(
      1.0,
      mp.gamma *
        (aMack / (aMack + Math.pow(mConvTh, mp.gamma))) *
        ((-Math.log(mTh) * mTh) / Math.max(mConvTh, 1e-6)) *
        (((mp.rMax - mp.rMin) * mackSoluble(eThSafe)) / Math.max(rRef, 1e-12))
    );
    const phiBot = new Float64Array(ny * nx);
    const invEff = 1.0 / effExp;
    for (let i = 0; i < ny * nx; i++) {
      phiBot[i] = eThSafe * Math.pow(Math.max(tDev / Math.max(tClear[i], 1e-9), 0.0), invEff);
    }
    return phiBot;
  }

  // Exact 2D spatial-hash nearest-neighbor index (zero search-window truncation; matches scipy cKDTree)
  function build2DSpatialIndex(pts, cellNm) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < pts.length; i += 2) {
      const x = pts[i], y = pts[i + 1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const cs = Math.max(1.0, cellNm);
    const gw = Math.max(1, Math.floor((maxX - minX) / cs) + 1);
    const gh = Math.max(1, Math.floor((maxY - minY) / cs) + 1);
    const buckets = new Array(gw * gh);
    for (let i = 0; i < pts.length; i += 2) {
      const bx = Math.max(0, Math.min(gw - 1, Math.floor((pts[i] - minX) / cs)));
      const by = Math.max(0, Math.min(gh - 1, Math.floor((pts[i + 1] - minY) / cs)));
      const bIdx = by * gw + bx;
      if (!buckets[bIdx]) buckets[bIdx] = [i];
      else buckets[bIdx].push(i);
    }

    return {
      nearestDist(qx, qy) {
        const cx = Math.max(0, Math.min(gw - 1, Math.floor((qx - minX) / cs)));
        const cy = Math.max(0, Math.min(gh - 1, Math.floor((qy - minY) / cs)));
        let bestD2 = Infinity;
        const maxR = Math.max(gw, gh);

        for (let r = 0; r <= maxR; r++) {
          // Lower bound distance from (qx, qy) to any bucket outside ring (r - 1)
          if (r >= 2) {
            const minGap = (r - 1) * cs;
            if (minGap * minGap >= bestD2) break;
          }
          const y0 = Math.max(0, cy - r);
          const y1 = Math.min(gh - 1, cy + r);
          const x0 = Math.max(0, cx - r);
          const x1 = Math.min(gw - 1, cx + r);
          for (let by = y0; by <= y1; by++) {
            const edgeY = by === cy - r || by === cy + r;
            for (let bx = x0; bx <= x1; bx++) {
              if (r > 0 && !edgeY && bx !== cx - r && bx !== cx + r) continue;
              const arr = buckets[by * gw + bx];
              if (!arr) continue;
              for (let k = 0; k < arr.length; k++) {
                const pi = arr[k];
                const dx = pts[pi] - qx;
                const dy = pts[pi + 1] - qy;
                const d2 = dx * dx + dy * dy;
                if (d2 < bestD2) bestD2 = d2;
              }
            }
          }
        }
        return Math.sqrt(bestD2);
      },
    };
  }

  function labelComponents4(binary, ny, nx) {
    const n = ny * nx;
    const labels = new Int32Array(n);
    const queue = new Int32Array(n);
    let nextLabel = 0;
    for (let i = 0; i < n; i++) {
      if (!binary[i] || labels[i] !== 0) continue;
      nextLabel++;
      let head = 0;
      let tail = 0;
      queue[tail++] = i;
      labels[i] = nextLabel;
      while (head < tail) {
        const cur = queue[head++];
        const y = Math.floor(cur / nx);
        const x = cur - y * nx;
        if (x > 0 && binary[cur - 1] && labels[cur - 1] === 0) {
          labels[cur - 1] = nextLabel;
          queue[tail++] = cur - 1;
        }
        if (x + 1 < nx && binary[cur + 1] && labels[cur + 1] === 0) {
          labels[cur + 1] = nextLabel;
          queue[tail++] = cur + 1;
        }
        if (y > 0 && binary[cur - nx] && labels[cur - nx] === 0) {
          labels[cur - nx] = nextLabel;
          queue[tail++] = cur - nx;
        }
        if (y + 1 < ny && binary[cur + nx] && labels[cur + nx] === 0) {
          labels[cur + nx] = nextLabel;
          queue[tail++] = cur + nx;
        }
      }
    }
    return { labels, count: nextLabel };
  }

  function countBridgingPixels(target, energy, ny, nx, eTh) {
    const n = ny * nx;
    const tgtBool = new Uint8Array(n);
    const clrBool = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      tgtBool[i] = target[i] > 0.5 ? 1 : 0;
      clrBool[i] = energy[i] >= eTh ? 1 : 0;
    }

    const detached = new Uint8Array(n);
    let detachedCnt = 0;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const idx = y * nx + x;
        if (tgtBool[idx] || !clrBool[idx]) continue;
        let nearTarget = false;
        for (let dy = -2; dy <= 2 && !nearTarget; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= ny) continue;
          for (let dx = -2; dx <= 2; dx++) {
            const xx = x + dx;
            if (xx >= 0 && xx < nx && tgtBool[yy * nx + xx]) {
              nearTarget = true;
              break;
            }
          }
        }
        if (!nearTarget) {
          detached[idx] = 1;
          detachedCnt++;
        }
      }
    }

    const tgtComp = labelComponents4(tgtBool, ny, nx);
    if (tgtComp.count < 2) return detachedCnt;
    const clrComp = labelComponents4(clrBool, ny, nx);
    if (clrComp.count === 0) return detachedCnt;

    // Track distinct target labels overlapping each cleared component
    const touched = new Array(clrComp.count + 1);
    for (let i = 0; i < n; i++) {
      const cId = clrComp.labels[i];
      const tId = tgtComp.labels[i];
      if (cId === 0 || tId === 0) continue;
      let s = touched[cId];
      if (!s) {
        s = new Set();
        touched[cId] = s;
      }
      s.add(tId);
    }

    const bridgedClr = new Uint8Array(clrComp.count + 1);
    let anyBridged = false;
    for (let cId = 1; cId <= clrComp.count; cId++) {
      if (touched[cId] && touched[cId].size >= 2) {
        bridgedClr[cId] = 1;
        anyBridged = true;
      }
    }
    if (!anyBridged) return detachedCnt;

    let total = 0;
    for (let i = 0; i < n; i++) {
      if (detached[i] || (clrBool[i] && !tgtBool[i] && bridgedClr[clrComp.labels[i]])) {
        total++;
      }
    }
    return total;
  }

  // Exact uncapped 2D sub-pixel Marching-Squares bidirectional EPE, Corner EPE, bridging & 2D Boundary-Band NILS
  // Aligned 1-to-1 with Python `src/ebl_sim/evaluation/metrics.py`
  function evaluateContourMetrics(target, energy, ny, nx, dxNm, eTh, nominalCdNm, cornerRadiusNm = 15.0) {
    const cx = (nx - 1) * 0.5;
    const cy = (ny - 1) * 0.5;

    // 1. Target half-pixel cell interfaces (equal weight = 1 per dxNm Manhattan edge segment)
    const tList = [];
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      const yNm = (y - cy) * dxNm;
      for (let x = 0; x < nx - 1; x++) {
        if ((target[off + x] > 0.5) !== (target[off + x + 1] > 0.5)) {
          tList.push((x + 0.5 - cx) * dxNm, yNm);
        }
      }
    }
    for (let y = 0; y < ny - 1; y++) {
      const yMidNm = (y + 0.5 - cy) * dxNm;
      for (let x = 0; x < nx; x++) {
        if ((target[y * nx + x] > 0.5) !== (target[(y + 1) * nx + x] > 0.5)) {
          tList.push((x - cx) * dxNm, yMidNm);
        }
      }
    }

    // 2. Printed sub-pixel isocontour crossings (E == eTh)
    const pList = [];
    for (let y = 0; y < ny; y++) {
      const off = y * nx;
      const yNm = (y - cy) * dxNm;
      for (let x = 0; x < nx - 1; x++) {
        const e0 = energy[off + x];
        const e1 = energy[off + x + 1];
        if ((e0 >= eTh) !== (e1 >= eTh)) {
          const denom = e1 - e0;
          const t = Math.abs(denom) > 1e-12 ? Math.max(0.0, Math.min(1.0, (eTh - e0) / denom)) : 0.5;
          pList.push((x - cx + t) * dxNm, yNm);
        }
      }
    }
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx; x++) {
        const e0 = energy[y * nx + x];
        const e1 = energy[(y + 1) * nx + x];
        if ((e0 >= eTh) !== (e1 >= eTh)) {
          const denom = e1 - e0;
          const t = Math.abs(denom) > 1e-12 ? Math.max(0.0, Math.min(1.0, (eTh - e0) / denom)) : 0.5;
          pList.push((x - cx) * dxNm, (y - cy + t) * dxNm);
        }
      }
    }

    // 3. Clearing fraction & topological + detached bridging detection
    let coreCnt = 0, coreCleared = 0, allTgt = 0, allTgtCleared = 0;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const idx = y * nx + x;
        const isIn = target[idx] > 0.5;
        const isClr = energy[idx] >= eTh;
        if (isIn) {
          allTgt++;
          if (isClr) allTgtCleared++;
          const eroded =
            y > 0 &&
            y < ny - 1 &&
            x > 0 &&
            x < nx - 1 &&
            target[(y - 1) * nx + x] > 0.5 &&
            target[(y + 1) * nx + x] > 0.5 &&
            target[y * nx + x - 1] > 0.5 &&
            target[y * nx + x + 1] > 0.5;
          if (eroded) {
            coreCnt++;
            if (isClr) coreCleared++;
          }
        }
      }
    }
    const bridging = countBridgingPixels(target, energy, ny, nx, eTh);
    const clearingFraction =
      coreCnt > 0 ? coreCleared / coreCnt : allTgt > 0 ? allTgtCleared / allTgt : 1.0;

    const nT = tList.length >> 1;
    const nP = pList.length >> 1;
    if (nT === 0) {
      return {
        epe_rms_nm: 0.0,
        corner_epe_nm: 0.0,
        max_epe_nm: 0.0,
        edge_nils: 0.0,
        clearing_fraction: clearingFraction,
        bridging_pixels: bridging,
        uncleared: false,
      };
    }

    // Explicit non-clearing detection when E < eTh everywhere (or flooded everywhere)
    if (nP === 0) {
      const failVal = 0.5 * nominalCdNm;
      return {
        epe_rms_nm: failVal,
        corner_epe_nm: failVal,
        max_epe_nm: failVal,
        edge_nils: 0.0,
        clearing_fraction: clearingFraction,
        bridging_pixels: bridging,
        uncleared: true,
      };
    }

    // 4. 2D Manhattan vertices (2x2 block sum == 1, 3, or diagonal-2) and corner inclusion radius
    const cList = [];
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        const b00 = target[y * nx + x] > 0.5 ? 1 : 0;
        const b01 = target[y * nx + x + 1] > 0.5 ? 1 : 0;
        const b10 = target[(y + 1) * nx + x] > 0.5 ? 1 : 0;
        const b11 = target[(y + 1) * nx + x + 1] > 0.5 ? 1 : 0;
        const s = b00 + b01 + b10 + b11;
        if (s === 1 || s === 3 || (s === 2 && b00 === b11)) {
          cList.push((x + 0.5 - cx) * dxNm, (y + 0.5 - cy) * dxNm);
        }
      }
    }
    const radNm = cornerRadiusNm === null || cornerRadiusNm === undefined ? 3.0 * dxNm : cornerRadiusNm;
    const cornerIndex = cList.length > 0 ? build2DSpatialIndex(Float64Array.from(cList), Math.max(radNm, 3.0 * dxNm)) : null;
    const cornerRadNm = radNm + 1e-9;

    const tPts = Float64Array.from(tList);
    const pPts = Float64Array.from(pList);
    const cellNm = Math.max(2.0 * dxNm, 15.0);
    const pIndex = build2DSpatialIndex(pPts, cellNm);
    const tIndex = build2DSpatialIndex(tPts, cellNm);

    let sumSqAll = 0.0;
    let maxEpe = 0.0;
    let cornerSumSq = 0.0;
    let cornerCnt = 0;

    for (let i = 0; i < nT; i++) {
      const tx = tPts[2 * i], ty = tPts[2 * i + 1];
      const d = pIndex.nearestDist(tx, ty);
      const d2 = d * d;
      sumSqAll += d2;
      if (d > maxEpe) maxEpe = d;
      if (cornerIndex && cornerIndex.nearestDist(tx, ty) <= cornerRadNm) {
        cornerSumSq += d2;
        cornerCnt++;
      }
    }

    for (let j = 0; j < nP; j++) {
      const px = pPts[2 * j], py = pPts[2 * j + 1];
      const d = tIndex.nearestDist(px, py);
      sumSqAll += d * d;
      if (d > maxEpe) maxEpe = d;
      if (cornerIndex && cornerIndex.nearestDist(px, py) <= cornerRadNm) {
        cornerSumSq += d * d;
        cornerCnt++;
      }
    }

    const epeRms = Math.sqrt(sumSqAll / (nT + nP));
    const cornerEpe = cornerCnt > 0 ? Math.sqrt(cornerSumSq / cornerCnt) : epeRms;

    // 5. 2D central-difference NILS on 1-px inside + 1-px outside boundary band B_1
    let gradSum = 0.0;
    let bandCnt = 0;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const idx = y * nx + x;
        const m0 = target[idx] > 0.5;
        let isBand = false;
        if (m0) {
          if (
            y === 0 ||
            y === ny - 1 ||
            x === 0 ||
            x === nx - 1 ||
            target[(y - 1) * nx + x] <= 0.5 ||
            target[(y + 1) * nx + x] <= 0.5 ||
            target[y * nx + x - 1] <= 0.5 ||
            target[y * nx + x + 1] <= 0.5
          ) {
            isBand = true;
          }
        } else {
          if (
            (y > 0 && target[(y - 1) * nx + x] > 0.5) ||
            (y < ny - 1 && target[(y + 1) * nx + x] > 0.5) ||
            (x > 0 && target[y * nx + x - 1] > 0.5) ||
            (x < nx - 1 && target[y * nx + x + 1] > 0.5)
          ) {
            isBand = true;
          }
        }
        if (!isBand) continue;

        const gx =
          x === 0
            ? (energy[idx + 1] - energy[idx]) / dxNm
            : x === nx - 1
              ? (energy[idx] - energy[idx - 1]) / dxNm
              : (energy[idx + 1] - energy[idx - 1]) / (2.0 * dxNm);
        const gy =
          y === 0
            ? (energy[idx + nx] - energy[idx]) / dxNm
            : y === ny - 1
              ? (energy[idx] - energy[idx - nx]) / dxNm
              : (energy[idx + nx] - energy[idx - nx]) / (2.0 * dxNm);
        gradSum += Math.hypot(gx, gy);
        bandCnt++;
      }
    }
    const nils = bandCnt > 0 ? (nominalCdNm * (gradSum / bandCnt)) / Math.max(eTh, 1e-12) : 0.0;

    return {
      epe_rms_nm: epeRms,
      corner_epe_nm: cornerEpe,
      max_epe_nm: maxEpe,
      edge_nils: nils,
      clearing_fraction: clearingFraction,
      bridging_pixels: bridging,
      uncleared: false,
    };
  }

  function decodeRleDose(rle, levelValues, totalLen) {
    const out = new Float64Array(totalLen);
    let pos = 0;
    for (let i = 0; i < rle.length; i += 2) {
      const lv = rle[i];
      const cnt = rle[i + 1];
      const val = lv === 0 ? 0.0 : levelValues[lv - 1];
      if (val !== 0.0) {
        for (let k = 0; k < cnt && pos + k < totalLen; k++) out[pos + k] = val;
      }
      pos += cnt;
    }
    return out;
  }

  function rasterizeRectsNm(rectsNm, ny, nx, dxNm) {
    const mask = new Float64Array(ny * nx);
    const cx = (nx - 1) * 0.5;
    const cy = (ny - 1) * 0.5;
    const eps = 1e-9 * dxNm;
    for (let j = 0; j < ny; j++) {
      const yNm = (j - cy) * dxNm + eps;
      const off = j * nx;
      for (const r of rectsNm) {
        if (yNm >= r[1] && yNm < r[3]) {
          for (let i = 0; i < nx; i++) {
            const xNm = (i - cx) * dxNm + eps;
            if (xNm >= r[0] && xNm < r[2]) mask[off + i] = 1.0;
          }
        }
      }
    }
    return mask;
  }

  function rasterizePolygonsNm(polygonsNm, ny, nx, dxNm) {
    const mask = new Float64Array(ny * nx);
    if (!polygonsNm || polygonsNm.length === 0) return mask;
    const cx = (nx - 1) * 0.5;
    const cy = (ny - 1) * 0.5;
    const eps = 1e-9 * Math.max(dxNm, 1.0);

    // Precompute bounding boxes for fast row/polygon rejection
    const prepared = [];
    for (const poly of polygonsNm) {
      if (!poly || poly.length < 3) continue;
      let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
      for (let k = 0; k < poly.length; k++) {
        const px = poly[k][0];
        const py = poly[k][1];
        if (px < xMin) xMin = px;
        if (px > xMax) xMax = px;
        if (py < yMin) yMin = py;
        if (py > yMax) yMax = py;
      }
      prepared.push({ poly, xMin, xMax, yMin, yMax });
    }

    for (let j = 0; j < ny; j++) {
      const yTest = (j - cy) * dxNm + eps;
      const off = j * nx;
      for (let pIdx = 0; pIdx < prepared.length; pIdx++) {
        const item = prepared[pIdx];
        if (yTest < item.yMin || yTest >= item.yMax) continue;
        const poly = item.poly;
        const nV = poly.length;
        const xs = [];
        for (let k = 0, prev = nV - 1; k < nV; prev = k++) {
          const x0 = poly[prev][0];
          const y0 = poly[prev][1];
          const x1 = poly[k][0];
          const y1 = poly[k][1];
          if ((y0 <= yTest && y1 > yTest) || (y1 <= yTest && y0 > yTest)) {
            xs.push(x0 + ((yTest - y0) * (x1 - x0)) / (y1 - y0));
          }
        }
        if (xs.length < 2) continue;
        xs.sort((a, b) => a - b);
        for (let s = 0; s + 1 < xs.length; s += 2) {
          const xa = xs[s];
          const xb = xs[s + 1];
          const iStart = Math.max(0, Math.floor((xa - eps) / dxNm + cx));
          const iEnd = Math.min(nx - 1, Math.ceil((xb - eps) / dxNm + cx));
          for (let i = iStart; i <= iEnd; i++) {
            const xTest = (i - cx) * dxNm + eps;
            if (xTest >= xa && xTest < xb) {
              mask[off + i] = 1.0;
            }
          }
        }
      }
    }
    return mask;
  }

  global.EblPhysicsEngine = {
    erf,
    getOpenOperator,
    computeMacroEnergy,
    mergeCoalescedRectsFixedPoint,
    extractExactManhattanRects,
    quantizeAndCoalesce,
    solveUncorrected,
    solvePeceblWiener,
    solveUrpecRichardson,
    solveParikhSubshape,
    solveYaoPesaBinary,
    getMackParams,
    evaluate3dMackBottomField,
    evaluateContourMetrics,
    decodeRleDose,
    rasterizeRectsNm,
    rasterizePolygonsNm,
  };
})(typeof window !== "undefined" ? window : globalThis);

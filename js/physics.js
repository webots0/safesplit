/* ============================================================
 * physics.js — 轻量刚体物理引擎 (专为「平行夹爪抓取」场景设计)
 *
 *  · 刚体: 立方体 / 圆柱体 (位置 + 四元数姿态 + 线速度 + 角速度)
 *  · 接触: 顶点/采样点 vs 桌面平面, 采样点 vs 夹爪指垫平面
 *  · 求解: 顺序冲量法 (Sequential Impulse) + Baumgarte 位置修正
 *  · 摩擦: 库仑摩擦 (各向同性摩擦锥, 累积冲量钳制 → 自然产生静摩擦)
 *  · 手指: 沿夹爪开合轴的一维动力学体 (有质量/阻尼/限位),
 *          可接收电机力指令, 接触反力回传为 "力传感器" 原始测量
 *  · 夹爪基座 (机械臂末端) 为运动学体: 其平移/旋转速度参与相对速度
 *    计算, 因此提升时物体是被「真实摩擦力」带起的, 夹持力不足就会打滑
 * ============================================================ */
(function (root) {
  'use strict';
  const M = root.M;

  // ---------- 默认物理参数 ----------
  const DEFAULTS = {
    gravity: 9.81,
    frictionTable: 0.45, // 物体-桌面 摩擦系数
    frictionGrip: 0.65,  // 物体-橡胶指垫 摩擦系数
    linDamping: 0.02,    // 空气/滚动线性阻尼 (1/s)
    angDamping: 0.8,     // 角阻尼 (1/s, 近似滚动阻力)
    solverIterations: 14,
    baumgarte: 0.18,
    slop: 0.0003,
    pad: { halfWidth: 0.0425, halfHeight: 0.0475, thickness: 0.014 },
    finger: { mass: 0.07, railDamping: 8.0, minS: 0.002, maxS: 0.078 },
    object: {
      cube: { kind: 'box', halfX: 0.03, halfY: 0.03, halfZ: 0.03, mass: 0.35 },
      cylinder: { kind: 'cylinder', radius: 0.03, height: 0.09, mass: 0.45 },
      // 5 类目标物体（与 capture.js TARGET_TYPES 对应）
      yellow_box: { kind: 'box', halfX: 0.035, halfY: 0.0225, halfZ: 0.0225, mass: 0.40 },
      green_box: { kind: 'box', halfX: 0.02, halfY: 0.045, halfZ: 0.02, mass: 0.30 },
      purple_cylinder: { kind: 'cylinder', radius: 0.035, height: 0.04, mass: 0.50 },
    },
  };

  // ---------- 刚体 ----------
  class Body {
    constructor(shape, opts, pos) {
      this.shape = shape;
      this.mass = opts.mass;
      this.invMass = 1 / opts.mass;
      this.pos = [pos[0], pos[1], pos[2]];
      this.quat = [0, 0, 0, 1];
      this.vel = [0, 0, 0];
      this.angVel = [0, 0, 0];
      this._samples = [];

      if (shape === 'box') {
        this.hx = opts.halfX; this.hy = opts.halfY; this.hz = opts.halfZ;
        // 采样点: 8 顶点 + 6 面心 + 12 棱中点 = 26
        const pts = [];
        for (let sx = -1; sx <= 1; sx += 2)
          for (let sy = -1; sy <= 1; sy += 2)
            for (let sz = -1; sz <= 1; sz += 2)
              pts.push([sx * this.hx, sy * this.hy, sz * this.hz]);
        for (const [a, b, c] of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
          for (let s = -1; s <= 1; s += 2)
            pts.push([a * s * this.hx, b * s * this.hy, c * s * this.hz]);
        }
        for (let sx = -1; sx <= 1; sx += 2)
          for (let sy = -1; sy <= 1; sy += 2)
            for (let sz = -1; sz <= 1; sz += 2) {
              pts.push([sx * this.hx, sy * this.hy, 0]);
              pts.push([sx * this.hx, 0, sz * this.hz]);
              pts.push([0, sy * this.hy, sz * this.hz]);
            }
        this._samples = pts;
        const Ix = (opts.mass / 3) * (this.hy * this.hy + this.hz * this.hz);
        const Iy = (opts.mass / 3) * (this.hx * this.hx + this.hz * this.hz);
        const Iz = (opts.mass / 3) * (this.hx * this.hx + this.hy * this.hy);
        this.invInertiaLocal = [1 / Ix, 1 / Iy, 1 / Iz];
        this.boundRadius = Math.hypot(this.hx, this.hy, this.hz);
      } else {
        this.radius = opts.radius;
        this.height = opts.height;
        const r = opts.radius, hh = opts.height * 0.5;
        // 圆柱采样点: 上/中/下三圈各 16 点 + 顶/底圆心
        const N = 16;
        for (let ring = -1; ring <= 1; ring++) {
          for (let i = 0; i < N; i++) {
            const a = (i / N) * Math.PI * 2;
            this._samples.push([Math.cos(a) * r, ring * hh, Math.sin(a) * r]);
          }
        }
        this._samples.push([0, hh, 0], [0, -hh, 0]);
        const Id = (opts.mass * (3 * r * r + opts.height * opts.height)) / 12;
        const Ia = 0.5 * opts.mass * r * r;
        this.invInertiaLocal = [1 / Id, 1 / Ia, 1 / Id];
        this.boundRadius = Math.hypot(r, hh);
      }
      this.sampleWorld = new Array(this._samples.length);
      for (let i = 0; i < this._samples.length; i++) this.sampleWorld[i] = [0, 0, 0];
    }

    // I_world⁻¹ * v  (先转到局部系乘对角阵, 再转回世界系)
    invInertiaMul(v) {
      const l = M.qRotate(M.qConj(this.quat), v);
      l[0] *= this.invInertiaLocal[0];
      l[1] *= this.invInertiaLocal[1];
      l[2] *= this.invInertiaLocal[2];
      return M.qRotate(this.quat, l);
    }

    updateSampleWorld() {
      const q = this.quat, p = this.pos;
      for (let i = 0; i < this._samples.length; i++) {
        const s = this._samples[i];
        const r = M.qRotate(q, s);
        const w = this.sampleWorld[i];
        w[0] = r[0] + p[0]; w[1] = r[1] + p[1]; w[2] = r[2] + p[2];
      }
    }

    reset(pos, quat) {
      this.pos = [pos[0], pos[1], pos[2]];
      this.quat = quat ? [quat[0], quat[1], quat[2], quat[3]] : [0, 0, 0, 1];
      this.vel = [0, 0, 0];
      this.angVel = [0, 0, 0];
      this.updateSampleWorld();
    }
  }

  // ---------- 物理世界 ----------
  class World {
    constructor(config) {
      this.cfg = Object.assign({}, DEFAULTS, config || {});
      this.cfg.pad = Object.assign({}, DEFAULTS.pad, (config && config.pad) || {});
      this.cfg.finger = Object.assign({}, DEFAULTS.finger, (config && config.finger) || {});
      this.cfg.object = {};
      for (const k of Object.keys(DEFAULTS.object)) {
        this.cfg.object[k] = Object.assign({}, DEFAULTS.object[k], config && config.object && config.object[k]);
      }
      this.body = null;
      this.objectType = null;
      // 手指状态: 0 = 右指 (+u 侧), 1 = 左指 (-u 侧)
      const f = this.cfg.finger;
      this.fingers = [
        { s: 0.058, v: 0 },
        { s: 0.058, v: 0 },
      ];
      // 末端工具位姿/速度 (由机械臂控制器每步写入)
      this.tool = {
        pos: [0, 0, 0],
        yaw: 0,
        vel: [0, 0, 0],
        angVelY: 0,
      };
      this.contacts = [];
      this.sensorRaw = [0, 0]; // N, 每根手指法向接触合力
      this.sensorImpulse = [0, 0];
      this.lastContactCount = 0;
    }

    setObject(type, pos, quat) {
      const opts = this.cfg.object[type];
      if (!opts) throw new Error('unknown object type: ' + type);
      this.objectType = type;
      const shape = opts.kind || (type === 'cube' ? 'box' : 'cylinder');
      const restY = shape === 'box' ? opts.halfY : opts.height * 0.5;
      this.body = new Body(shape, opts, [pos[0], restY + (pos[1] || 0), pos[2]]);
      if (quat) this.body.quat = [quat[0], quat[1], quat[2], quat[3]];
      this.body.updateSampleWorld();
      this.body.objType = type;
      return this.body;
    }

    setFingersOpen(s) {
      this.fingers[0] = { s, v: 0 };
      this.fingers[1] = { s, v: 0 };
    }

    setTool(pos, yaw, vel, angVelY) {
      const t = this.tool;
      t.pos[0] = pos[0]; t.pos[1] = pos[1]; t.pos[2] = pos[2];
      t.yaw = yaw;
      t.vel[0] = vel[0]; t.vel[1] = vel[1]; t.vel[2] = vel[2];
      t.angVelY = angVelY;
    }

    _buildContacts() {
      const contacts = [];
      const body = this.body;
      if (!body) return contacts;
      const cfg = this.cfg;
      const pad = cfg.pad;
      const fingers = this.fingers;
      const s0 = fingers[0].s, s1 = fingers[1].s;

      // 夹爪局部系: u = 开合轴 (+Z 方向随偏航旋转), d = 水平前向
      const cy = Math.cos(this.tool.yaw), sy = Math.sin(this.tool.yaw);
      const u = [-sy, 0, cy];
      const d = [cy, 0, sy];
      const tp = this.tool.pos;
      const hw = pad.halfWidth, hh = pad.halfHeight, thick = pad.thickness;

      // 物体中心在夹爪开合轴上的坐标 (判断物体位于两指之间还是夹爪外侧)
      const bodyA = (body.pos[0] - tp[0]) * u[0] + (body.pos[2] - tp[2]) * u[2];

      // ---------- 立方体: 面-面接触补丁 ----------
      // 橡胶指垫有微小柔顺性: 当立方体某面基本平行于指垫时,
      // 用该面的 4 个角点作为均匀分布的接触补丁 (相同穿透深度),
      // 避免刚性点接触只压在单个角上导致虚假的翻转力矩.
      // 仅当物体位于两指之间 (抓取) 时启用; 推动任务中物体在夹爪外侧,
      // 由下方外侧接触面逻辑处理.
      const patchDone = [false, false];
      if (body.shape === 'box' && Math.abs(bodyA) < s0 + thick + 0.012) {
        const q = body.quat;
        const axesW = [
          M.qRotate(q, [1, 0, 0]),
          M.qRotate(q, [0, 1, 0]),
          M.qRotate(q, [0, 0, 1]),
        ];
        const halves = [body.hx, body.hy, body.hz];
        for (let f = 0; f < 2; f++) {
          const dir = f === 0 ? u : [-u[0], 0, -u[2]]; // 指向该手指的物体面外法向
          let bestDot = -2, bestK = 0, bestSign = 1;
          for (let k = 0; k < 3; k++) {
            for (let sgn = -1; sgn <= 1; sgn += 2) {
              const dd = (axesW[k][0] * dir[0] + axesW[k][1] * dir[1] + axesW[k][2] * dir[2]) * sgn;
              if (dd > bestDot) { bestDot = dd; bestK = k; bestSign = sgn; }
            }
          }
          if (bestDot < 0.975) continue; // 超过约 13° 面不平行, 交给采样点接触
          const j = (bestK + 1) % 3, m = (bestK + 2) % 3;
          const corners = [];
          let ok = true;
          for (let sj = -1; sj <= 1; sj += 2) {
            for (let sm = -1; sm <= 1; sm += 2) {
              const loc = [0, 0, 0];
              loc[bestK] = bestSign * halves[bestK];
              loc[j] = sj * halves[j];
              loc[m] = sm * halves[m];
              const rw = M.qRotate(q, loc);
              const p = [rw[0] + body.pos[0], rw[1] + body.pos[1], rw[2] + body.pos[2]];
              const rx = p[0] - tp[0], ry = p[1] - tp[1], rz = p[2] - tp[2];
              const b = rx * d[0] + rz * d[2];
              if (Math.abs(b) > hw + 0.006 || Math.abs(ry) > hh + 0.006) { ok = false; break; }
              const a = rx * u[0] + rz * u[2];
              const qn = f === 0 ? a : -a;
              const sf = f === 0 ? s0 : s1;
              corners.push({ p, depth: qn - sf });
            }
            if (!ok) break;
          }
          if (!ok) continue;
          patchDone[f] = true;
          let maxDepth = 0;
          for (const c of corners) if (c.depth > maxDepth) maxDepth = c.depth;
          if (maxDepth > 0) {
            const n = f === 0 ? [-u[0], 0, -u[2]] : [u[0], 0, u[2]];
            for (const c of corners) {
              contacts.push({ p: c.p, n, depth: maxDepth, finger: f, friction: cfg.frictionGrip });
            }
          }
        }
      }

      for (let i = 0; i < body.sampleWorld.length; i++) {
        const p = body.sampleWorld[i];

        // --- 桌面接触 (y = 0 平面) ---
        if (p[1] < 0) {
          contacts.push({
            p: [p[0], p[1], p[2]],
            n: [0, 1, 0],
            depth: -p[1],
            finger: -1,
            friction: cfg.frictionTable,
          });
        }

        // --- 指垫采样点接触 (圆柱体, 或立方体面未对齐时) ---
        const rx = p[0] - tp[0], ry = p[1] - tp[1], rz = p[2] - tp[2];
        if (Math.abs(ry) > hh + 0.004) continue;
        const a = rx * u[0] + rz * u[2]; // 沿开合轴坐标
        const b = rx * d[0] + rz * d[2]; // 沿指垫宽度方向坐标
        if (Math.abs(b) > hw + 0.004) continue;

        // 指垫沿开合轴占位: 右指 [s0, s0+thick], 左指 [-(s1+thick), -s1]
        for (let f = 0; f < 2; f++) {
          const aMin = f === 0 ? s0 : -(s1 + thick);
          const aMax = f === 0 ? s0 + thick : -s1;
          if (a <= aMin || a >= aMax) continue;
          const padCenter = (aMin + aMax) * 0.5;
          // 物体中心位于指垫内侧 → 内侧夹持面接触 (驱动手指力传感器)
          const innerSide = f === 0 ? bodyA < padCenter : bodyA > padCenter;
          if (innerSide) {
            if (patchDone[f]) continue;
            const n = f === 0 ? [-u[0], 0, -u[2]] : [u[0], 0, u[2]];
            const depth = f === 0 ? a - aMin : aMax - a;
            if (depth > 0) contacts.push({ p: [p[0], p[1], p[2]], n, depth, finger: f, friction: cfg.frictionGrip });
          } else {
            // 物体位于指垫外侧 → 夹爪外表面推动物体 (刚性工具面, 不驱动手指)
            const n = f === 0 ? [u[0], 0, u[2]] : [-u[0], 0, -u[2]];
            const depth = f === 0 ? aMax - a : a - aMin;
            if (depth > 0) contacts.push({ p: [p[0], p[1], p[2]], n, depth, finger: -2, friction: cfg.frictionGrip });
          }
        }
      }
      return contacts;
    }

    _prepareContacts(contacts) {
      const body = this.body;
      const cfg = this.cfg;
      // 对称平行夹爪: 两指通过联动机构保持 s0 = s1, 共享 DOF 质量 2m
      const mfInv = 1 / (2 * cfg.finger.mass);
      for (const c of contacts) {
        const n = c.n;
        const r = [c.p[0] - body.pos[0], c.p[1] - body.pos[1], c.p[2] - body.pos[2]];
        c.r = r;
        const rxn = M.cross(r, n);
        const invIrn = body.invInertiaMul(rxn);
        c.knInv = 1 / (body.invMass + M.dot(rxn, invIrn) + (c.finger >= 0 ? mfInv : 0));
        c.irn = invIrn;

        // 切向基
        let t1, t2;
        if (Math.abs(n[1]) > 0.7) {
          t1 = [1, 0, 0];
          t2 = [0, 0, 1];
        } else {
          t1 = [0, 1, 0];
          t2 = M.norm(M.cross(n, t1));
        }
        c.t1 = t1; c.t2 = t2;
        const r1 = M.cross(r, t1), r2 = M.cross(r, t2);
        c.kt1Inv = 1 / (body.invMass + M.dot(r1, body.invInertiaMul(r1)));
        c.kt2Inv = 1 / (body.invMass + M.dot(r2, body.invInertiaMul(r2)));
        c.jn = 0; c.jt1 = 0; c.jt2 = 0;
        c.finger = c.finger;
        c.depth = Math.min(c.depth, 0.03);
      }
    }

    _surfaceVel(p, finger, out) {
      // finger = -1: 桌面 (静止); finger = -2: 夹爪刚性外表面; 0/1: 左右手指
      if (finger === -1) { out[0] = 0; out[1] = 0; out[2] = 0; return out; }
      const t = this.tool;
      const rel = [p[0] - t.pos[0], p[1] - t.pos[1], p[2] - t.pos[2]];
      // ω × rel, ω = (0, angVelY, 0)
      const wxr = [t.angVelY * rel[2], 0, -t.angVelY * rel[0]];
      // 手指自身开合速度沿外法向 (右指 +u, 左指 -u); 刚性工具面无开合速度
      const cy = Math.cos(t.yaw), sy = Math.sin(t.yaw);
      const vf = finger >= 0 ? this.fingers[finger].v * (finger === 0 ? 1 : -1) : 0;
      out[0] = t.vel[0] + wxr[0] + (-sy) * vf;
      out[1] = t.vel[1] + wxr[1];
      out[2] = t.vel[2] + wxr[2] + cy * vf;
      return out;
    }

    _solve(contacts, dt, motorForce) {
      const body = this.body;
      const cfg = this.cfg;
      const mfInv = 1 / (2 * cfg.finger.mass);
      const beta = cfg.baumgarte, slop = cfg.slop;
      const iters = cfg.solverIterations;
      const vs = [0, 0, 0];
      const vp = [0, 0, 0];

      for (let iter = 0; iter < iters; iter++) {
        for (let ci = 0; ci < contacts.length; ci++) {
          const c = contacts[ci];
          const n = c.n, r = c.r;

          // ---- 法向冲量 ----
          const wxr = M.cross(body.angVel, r);
          vp[0] = body.vel[0] + wxr[0];
          vp[1] = body.vel[1] + wxr[1];
          vp[2] = body.vel[2] + wxr[2];
          this._surfaceVel(c.p, c.finger, vs);
          const vn = (vp[0] - vs[0]) * n[0] + (vp[1] - vs[1]) * n[1] + (vp[2] - vs[2]) * n[2];
          let bias = (beta / dt) * Math.max(c.depth - slop, 0);
          if (bias > 0.35) bias = 0.35;
          let lambda = (bias - vn) * c.knInv;
          let newJn = c.jn + lambda;
          if (newJn < 0) newJn = 0;
          const dJn = newJn - c.jn;
          if (dJn !== 0) {
            c.jn = newJn;
            body.vel[0] += n[0] * dJn * body.invMass;
            body.vel[1] += n[1] * dJn * body.invMass;
            body.vel[2] += n[2] * dJn * body.invMass;
            const irn = c.irn;
            body.angVel[0] += irn[0] * dJn;
            body.angVel[1] += irn[1] * dJn;
            body.angVel[2] += irn[2] * dJn;
            if (c.finger >= 0) { const dvf = dJn * mfInv; this.fingers[0].v += dvf; this.fingers[1].v += dvf; }
          }

          // ---- 摩擦 (两个切向) ----
          const maxF = c.friction * c.jn;
          for (let ti = 0; ti < 2; ti++) {
            const t = ti === 0 ? c.t1 : c.t2;
            const w2 = M.cross(body.angVel, r);
            vp[0] = body.vel[0] + w2[0];
            vp[1] = body.vel[1] + w2[1];
            vp[2] = body.vel[2] + w2[2];
            this._surfaceVel(c.p, c.finger, vs);
            const vt = (vp[0] - vs[0]) * t[0] + (vp[1] - vs[1]) * t[1] + (vp[2] - vs[2]) * t[2];
            const kInv = ti === 0 ? c.kt1Inv : c.kt2Inv;
            let acc = ti === 0 ? c.jt1 : c.jt2;
            let nj = acc - vt * kInv;
            if (nj > maxF) nj = maxF; else if (nj < -maxF) nj = -maxF;
            const dj = nj - acc;
            if (ti === 0) c.jt1 = nj; else c.jt2 = nj;
            if (dj !== 0) {
              body.vel[0] += t[0] * dj * body.invMass;
              body.vel[1] += t[1] * dj * body.invMass;
              body.vel[2] += t[2] * dj * body.invMass;
              const rt = M.cross(r, t);
              const irt = body.invInertiaMul(rt);
              body.angVel[0] += irt[0] * dj;
              body.angVel[1] += irt[1] * dj;
              body.angVel[2] += irt[2] * dj;
            }
          }
        }
      }
    }

    /**
     * 推进一个物理子步
     * @param {number} dt 固定步长 (s)
     * @param {number[]} motorForce 每根手指的电机指令力 (N), 正 = 张开方向, 负 = 夹紧方向
     * @returns {{sensorRaw:number[], contactCount:number}}
     */
    step(dt, motorForce) {
      const cfg = this.cfg;
      const body = this.body;
      const fcfg = cfg.finger;
      const fingers = this.fingers;

      // 1) 外力: 手指电机 + 导轨阻尼; 物体重力 + 阻尼
      {
        // 对称夹爪共享一个开合自由度: 广义力 = 两指电机力之和, 广义质量 = 2m
        const Fsum = motorForce ? motorForce[0] + motorForce[1] : 0;
        const v0 = fingers[0].v;
        const dv = ((Fsum - 2 * fcfg.railDamping * v0) / (2 * fcfg.mass)) * dt;
        fingers[0].v = v0 + dv;
        fingers[1].v = fingers[0].v;
      }
      if (body) {
        body.vel[1] -= cfg.gravity * dt;
        const ld = Math.exp(-cfg.linDamping * dt);
        body.vel[0] *= ld; body.vel[1] *= ld; body.vel[2] *= ld;
        const ad = Math.exp(-cfg.angDamping * dt);
        body.angVel[0] *= ad; body.angVel[1] *= ad; body.angVel[2] *= ad;
        body.updateSampleWorld();
      }

      // 2) 接触检测
      const contacts = this._buildContacts();
      this.contacts = contacts;
      this.lastContactCount = contacts.length;

      // 3) 冲量求解
      this.sensorImpulse[0] = 0;
      this.sensorImpulse[1] = 0;
      if (body && contacts.length) {
        this._prepareContacts(contacts);
        this._solve(contacts, dt, motorForce);
        for (const c of contacts) {
          if (c.finger >= 0) this.sensorImpulse[c.finger] += c.jn;
        }
      }
      this.sensorRaw[0] = this.sensorImpulse[0] / dt;
      this.sensorRaw[1] = this.sensorImpulse[1] / dt;

      // 4) 位置积分
      if (body) {
        body.pos[0] += body.vel[0] * dt;
        body.pos[1] += body.vel[1] * dt;
        body.pos[2] += body.vel[2] * dt;
        if (Math.hypot(body.angVel[0], body.angVel[1], body.angVel[2]) > 1e-9) {
          body.quat = M.qIntegrate(body.quat, body.angVel, dt);
        }
      }
      {
        let s = fingers[0].s + fingers[0].v * dt;
        let v = fingers[0].v;
        if (s < fcfg.minS) { s = fcfg.minS; if (v < 0) v = 0; }
        if (s > fcfg.maxS) { s = fcfg.maxS; if (v > 0) v = 0; }
        fingers[0].s = s; fingers[0].v = v;
        fingers[1].s = s; fingers[1].v = v;
      }
      return { sensorRaw: this.sensorRaw, contactCount: contacts.length };
    }
  }

  const Phys = { World, Body, DEFAULTS };
  root.Phys = Phys;
})(typeof window !== 'undefined' ? window : globalThis);

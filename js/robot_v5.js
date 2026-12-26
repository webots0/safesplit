/* ============================================================
 * robot_v5.js — 基于 robot.js，move 任务改为力控夹持水平拖动（支持全桌面任意方向）
 * 旧 js/robot.js 保持不变；仅 capture_v5 采集场景加载此副本
 * (纯 JS, 不依赖 three.js, 可在 Node 中无头仿真测试)
 *
 *  机械臂 (4 自由度: 底座偏航 + 肩 + 肘 + 腕俯仰, 末端始终竖直向下)
 *    · 解析逆运动学 (两连杆 + 几何约束, 肘上构型)
 *    · 笛卡尔空间最小加加速度 (五次多项式) 轨迹规划
 *    · 关节空间 PD + 重力前馈伺服, 带关节力矩饱和
 *    · 刚性关节动力学积分 (惯量/阻尼/重力负载)
 *
 *  夹爪 (平行两指, 1 自由度)
 *    · 手指为真实一维动力学体 (见 physics.js)
 *    · 位置/速度模式: 张开、闭合接近
 *    · 力控模式: 接触检测后切换, 目标力最小加加速度斜坡 +
 *      力前馈 + PI 反馈, 电机力饱和; 力传感器含惯性滤波与噪声
 *    · 提升时依靠真实摩擦力: 夹持力不足 → 物体打滑/滑落并报警
 * ============================================================ */
(function (root) {
  'use strict';
  const M = root.M;
  const Phys = root.Phys;

  const ARM = {
    base: [-0.45, 0, 0],
    h0: 0.22,
    L1: 0.34,
    L2: 0.32,
    Lg: 0.15,
    homeT: [-0.20, 0.30, 0.0],
    pick: { x: 0.03, z: 0.0 },
    place: { x: 0.03, z: 0.20 },
    preGraspY: 0.17,
    graspY: 0.05,
    liftY: 0.18,
    sOpen: 0.058,
    // 关节惯量 / 力矩限幅
    jointInertia: [0.8, 1.6, 0.6, 0.03],
    jointTorqueMax: [70, 120, 60, 12],
    jointDamping: [1.2, 2.0, 1.2, 0.12],
    // 重力前馈质量参数
    m1: 1.1, m2: 0.75, m3: 0.55, lge: 0.10, g: 9.81,
    GRAV_BIAS: 0, // 可注入前馈失配, 用于演示控制器鲁棒性 (默认 0)
  };

  // 夹爪控制参数
  const GRIP = {
    approachSpeed: 0.05, // m/s 闭合速度
    openSpeed: 0.058,    // m/s 张开速度
    kv: 20,              // 速度环增益 N/(m/s)
    fMaxApproach: 18,    // 接近阶段电机力限幅 N
    kpF: 0.22,           // 力环比例 (N/N)
    kiF: 2.6,            // 力环积分
    iLimit: 6,           // 积分限幅 N
    fMaxForce: 45,       // 力控阶段最大夹持力 N
    sensorTau: 0.02,     // 力传感器一阶滤波时间常数 s
    sensorNoise: 0.025,  // 力传感器噪声幅值 N
    contactThreshold: 0.45, // 接触判定阈值 N
    rampDur: 0.6,        // 目标力加载时间 s
    settleDur: 0.35,     // 力稳定保持时间 s
  };

  const MANUAL_DT = 0.25; // 策略动作块默认决策步长（4Hz）

  const PHASES = [
    { key: 'OPEN', label: '张开夹爪' },
    { key: 'MOVE_ABOVE', label: '移至上空' },
    { key: 'DESCEND', label: '下降接近' },
    { key: 'CLOSE', label: '闭合接触' },
    { key: 'FORCE_RAMP', label: '力控加载' },
    { key: 'LIFT', label: '提升物体' },
    { key: 'TRANSPORT', label: '水平搬运' },
    { key: 'LOWER', label: '下放物体' },
    { key: 'RELEASE', label: '释放物体' },
    { key: 'RETRACT', label: '抬臂回收' },
    { key: 'HOME', label: '返回原点' },
  ];
  const PHASE_INDEX = {};
  PHASES.forEach((p, i) => { PHASE_INDEX[p.key] = i; });

  let _uid = 0;

  class Simulator {
    constructor(opts) {
      opts = opts || {};
      const A = ARM;
      this.id = ++_uid;
      this.A = ARM;
      this.world = new Phys.World({
        solverIterations: 14,
        frictionTable: 0.45,
        frictionGrip: 0.65,
      });
      this.objectType = opts.objectType || 'cube';
      this.task = opts.task || 'pick'; // 'pick' | 'move'
      this.manual = !!opts.manual; // true = 由策略动作直接驱动（闭环测试）
      this.forceTarget = opts.forceTarget != null ? opts.forceTarget : 8.0;
      this.speed = 1;
      this.seed = opts.seed != null ? opts.seed : 20261215;
      this.objectPos = opts.objectPos ? { x: opts.objectPos.x, z: opts.objectPos.z } : { x: A.pick.x, z: A.pick.z };
      this.place = opts.place ? { x: opts.place.x, z: opts.place.z } : { x: A.place.x, z: A.place.z };
      this.pushY = opts.pushY != null ? opts.pushY : 0.055;
      this.reset(this.objectType);
    }

    // ---------------- 初始化 / 重置 ----------------
    reset(objectType) {
      if (objectType) this.objectType = objectType;
      const w = this.world;
      const A = this.A;
      // 物体放在指定初始位置静止
      w.setObject(this.objectType, [this.objectPos.x, 0, this.objectPos.z]);
      w.setFingersOpen(A.sOpen);
      this.body = w.body;

      // 机械臂初始关节由 IK 求得 (静止于 home)
      const q0 = this.solveIK(A.homeT);
      this.q = q0.slice();
      this.qd = [0, 0, 0, 0];
      this.tDes = A.homeT.slice();
      this.traj = null;
      this.toolPos = A.homeT.slice();
      this.toolYaw = q0[0];
      this.toolVel = [0, 0, 0];
      this.angVelY = 0;
      this._prevToolPos = A.homeT.slice();
      this._prevYaw = q0[0];
      this._jointErr = [0, 0, 0, 0];
      this._jointTau = [0, 0, 0, 0];
      this._prevQDes = q0.slice();
      this.qDesCurrent = q0.slice();
      // 手动/策略驱动模式：关节目标轨迹 + 夹爪目标开口
      this._manualFrom = q0.slice();
      this._manualDelta = [0, 0, 0, 0];
      this._manualQTarget = q0.slice();
      this._manualPrevTarget = null;
      this._manualSeg = null;
      this._manualT = 0;
      this._manualDur = MANUAL_DT;
      this._manualActive = false;
      this.gapTarget = A.sOpen;
      // 位置模式下最近一次离散模式：'open' | 'close'
      // 与数据采集脚本一致：move 推动任务的初始夹爪模式为 close（先闭合再推动），pick 为 open
      this.manualGripPosMode = this.task === 'move' ? 'close' : 'open';

      // 力传感器
      this.forceSensor = [0, 0];
      this._pendingRaw = [0, 0];
      this.noise = [0, 0];
      this._rng = M.makeRng(this.seed);

      // 夹爪控制状态
      this.gripMode = 'pos'; // 'pos' | 'force'
      this.gripCmd = this.manual ? 'target' : (this.task === 'move' ? 'close' : 'open');
      this.forceDes = 0;
      this._forceI = [0, 0];
      this._rampStart = 0;
      this.motorForce = [0, 0];

      // 状态机
      this.state = 'IDLE';
      this.stateT = 0;
      this.time = 0;
      this.timeScale = 1;
      this.running = false;
      this.completed = false;
      this.failed = false;
      this.failReason = '';
      this.failPhase = '';
      this.slip = 0;         // 物体相对夹爪下滑位移 (m)
      this.slipping = false;
      this.maxSlip = 0;
      this.graspOffset = 0;
      this.minForceAtStart = 0;
      this.releaseCount = 0;
      this._pickCenter = { x: this.objectPos.x, z: this.objectPos.z };
      this.maxForceError = 0;
      this._checkpoint = null;
      this.lastContactCount = 0;
      // 推动任务参数
      this._objHalfZ = 0.03;
      this._behindZ = 0;
      this._pushEndZ = this.place.z;
      this._syncToolToWorld(0);
    }

    start() {
      if (this.state !== 'IDLE') return false;
      this.running = true;
      this.completed = false;
      this.failed = false;
      this.failReason = '';
      this.failPhase = '';
      this.maxSlip = 0;
      this.slipping = false;
      this.slip = 0;
      this.maxForceError = 0;
      this.minForceAtStart = this.minGripForce;
      const obj = this.world.cfg.object[this.objectType];
      this.objectMass = obj.mass;
      this._enter('OPEN');
      return true;
    }

    _enter(state) {
      this.state = state;
      this.stateT = 0;
      if (PHASE_INDEX[state] != null) {
        // no-op: UI highlights current state
      }
    }

    // ---------------- 运动学 ----------------
    solveIK(T) {
      const A = this.A;
      const L1 = A.L1, L2 = A.L2;
      const dx = T[0] - A.base[0], dz = T[2] - A.base[2];
      let r = Math.hypot(dx, dz);
      if (r < 1e-5) r = 1e-5;
      const yaw = Math.atan2(dz, dx);
      const wr = r;
      const wy = T[1] + A.Lg - A.h0;
      let D = Math.hypot(wr, wy);
      const Dmin = Math.abs(L1 - L2) + 0.02;
      const Dmax = L1 + L2 - 0.008;
      if (D < Dmin) D = Dmin;
      if (D > Dmax) D = Dmax;
      // 若超出工作空间, 沿方向修正目标 (仅用于极端情况)
      if (Math.hypot(wr, wy) < Dmin || Math.hypot(wr, wy) > Dmax) {
        const dirR = wr / Math.hypot(wr, wy), dirY = wy / Math.hypot(wr, wy);
        r = D * dirR;
      }
      const cosG = M.clamp((D * D + L1 * L1 - L2 * L2) / (2 * L1 * D), -1, 1);
      const gamma = Math.acos(cosG);
      const a2 = Math.atan2(wy, wr) + gamma; // 肘上构型
      const ex = L1 * Math.cos(a2), ey = L1 * Math.sin(a2);
      const a3 = Math.atan2(wy - ey, wr - ex);
      return [yaw, a2, a3 - a2, -Math.PI * 0.5 - a3];
    }

    /** 正运动学: 由关节角计算末端夹爪中心位姿 */
    fk(q) {
      const A = this.A;
      const a2 = q[1], a3 = q[1] + q[2], a4 = a3 + q[3];
      const r = A.L1 * Math.cos(a2) + A.L2 * Math.cos(a3) + A.Lg * Math.cos(a4);
      const y = A.h0 + A.L1 * Math.sin(a2) + A.L2 * Math.sin(a3) + A.Lg * Math.sin(a4);
      const yaw = q[0];
      return {
        pos: [A.base[0] + r * Math.cos(yaw), y, A.base[2] + r * Math.sin(yaw)],
        yaw,
        toolAngle: a4,
      };
    }

    // ---------------- 轨迹规划 ----------------
    planMove(to, maxSpeed, minDur) {
      const dist = M.dist(this.tDes, to);
      const T = Math.max(minDur || 0.45, dist < 1e-6 ? 0.001 : (1.875 * dist) / maxSpeed);
      this.traj = { from: this.tDes.slice(), to: to.slice(), T, t: 0 };
      return T;
    }

    _updateTraj(dt) {
      if (!this.traj) return;
      const tr = this.traj;
      tr.t += dt;
      if (tr.t >= tr.T) {
        this.tDes = tr.to.slice();
        this.traj = null;
      } else {
        const s = M.minJerk(tr.t / tr.T);
        this.tDes = [
          tr.from[0] + (tr.to[0] - tr.from[0]) * s,
          tr.from[1] + (tr.to[1] - tr.from[1]) * s,
          tr.from[2] + (tr.to[2] - tr.from[2]) * s,
        ];
      }
    }

    // ---------------- 机械臂动力学/伺服 ----------------
    _gravTorque(q) {
      const A = this.A;
      const a2 = q[1], a3 = q[1] + q[2], a4 = a3 + q[3];
      const c2 = Math.cos(a2), c3 = Math.cos(a3), c4 = Math.cos(a4);
      const g = A.g * (1 + A.GRAV_BIAS);
      const t2 = g * (
        A.m1 * (A.L1 * 0.5) * c2 +
        A.m2 * (A.L1 * c2 + A.L2 * 0.5 * c3) +
        A.m3 * (A.L1 * c2 + A.L2 * c3 + A.lge * c4)
      );
      const t3 = g * (
        A.m2 * (A.L2 * 0.5) * c3 +
        A.m3 * (A.L2 * c3 + A.lge * c4)
      );
      const t4 = g * (A.m3 * A.lge * c4);
      return [0, t2, t3, t4];
    }

    _manualQDesAt(dt) {
      if (this._manualActive) {
        this._manualT += dt;
        if (this._manualT >= this._manualDur) {
          this._manualT = this._manualDur;
          this._manualActive = false;
        }
      }
      const seg = this._manualSeg;
      if (!seg) return this._manualQTarget.slice();
      const T = seg.dur;
      const s = this._manualActive ? M.clamp(this._manualT / T, 0, 1) : 1;
      const s2 = s * s, s3 = s2 * s;
      const h00 = 2 * s3 - 3 * s2 + 1;
      const h10 = s3 - 2 * s2 + s;
      const h01 = -2 * s3 + 3 * s2;
      const h11 = s3 - s2;
      const q = [0, 0, 0, 0];
      // 三次 Hermite 插值：用前后动作块估计边界速度，使决策边界 qd 接近示范的连续轨迹
      for (let i = 0; i < 4; i++) {
        q[i] = h00 * seg.from[i] + h10 * T * seg.m0[i] + h01 * seg.to[i] + h11 * T * seg.m1[i];
      }
      return q;
    }

    _startManualSegment(dq, dur, nextDq, trackGripper, act) {
      const cur = this._manualQTarget.slice();
      const cl = (v) => M.clamp(Number(v) || 0, -0.9, 0.9);
      const to = [0, 0, 0, 0];
      const nextD = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) {
        const d = cl(dq[i]);
        to[i] = cur[i] + d;
        nextD[i] = nextDq ? cl(nextDq[i]) : 0;
      }
      const prev = this._manualPrevTarget;
      const m0 = [0, 0, 0, 0], m1 = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) {
        const dcur = to[i] - cur[i];
        // 起点切向：有上一目标时用中心差分；首段从静止起步设为 0
        m0[i] = prev ? (to[i] - prev[i]) / (2 * dur) : 0;
        // 终点切向：有下一动作时用中心差分（to+nextD - cur）/(2T)，否则用本段平均速度
        m1[i] = nextDq ? ((to[i] + nextD[i]) - cur[i]) / (2 * dur) : dcur / dur;
      }
      this._manualPrevTarget = cur.slice();
      this._manualQTarget = to;
      this._manualFrom = cur.slice();
      this._manualDelta = [to[0] - cur[0], to[1] - cur[1], to[2] - cur[2], to[3] - cur[3]];
      this._manualSeg = { from: cur, to, m0, m1, dur };
      this._manualT = 0;
      this._manualDur = dur;
      this._manualActive = true;
      if (trackGripper && act) {
        const modeIdx = act.mode_idx != null ? act.mode_idx : 0;
        if (modeIdx === 2) {
          this.gripMode = 'force';
          this.forceDes = M.clamp(Number(act.f_target) || 0, 0, 45);
          this._forceI = [0, 0];
        } else {
          // 位置模式与数据采集脚本一致：open/close 用恒定速度驱动（不按每步 Δgap 做衰减跟踪），
          // 这样夹爪 gap_vel 与训练示范分布一致
          this.gripMode = 'pos';
          this.manualGripPosMode = modeIdx === 0 ? 'open' : 'close';
          this.gripCmd = modeIdx === 0 ? 'open' : 'close';
        }
      }
    }

    /** 策略直接驱动：输入结构化动作 {dq:[4] rad/0.25s, mode_idx:0/1/2, dgap:m, f_target:N}
     *  nextAct() 可选：动作块里的下一步动作，用于估计分段末端速度，保持关节速度连续 */
    applyManualAction(act, duration, nextAct) {
      const dur = duration || MANUAL_DT;
      const dq = act.dq || [0, 0, 0, 0];
      const nextDq = nextAct && nextAct.dq ? nextAct.dq : null;
      this._startManualSegment(dq, dur, nextDq, true, act);
    }

    applyManualHold(duration) {
      // 保持当前期望关节位置；夹爪保持当前目标
      const dur = duration || MANUAL_DT;
      this._startManualSegment([0, 0, 0, 0], dur, null, false, null);
    }

    getDesiredQ() {
      return this.qDesCurrent ? this.qDesCurrent.slice() : this.q.slice();
    }

    _updateArm(dt) {
      const A = this.A;
      let qDes;
      if (this.manual) {
        qDes = this._manualQDesAt(dt);
      } else {
        this._updateTraj(dt);
        qDes = this.solveIK(this.tDes);
      }
      this.qDesCurrent = qDes.slice();
      const grav = this._gravTorque(this.q);
      const gravDes = this._gravTorque(qDes);
      // 期望关节速度 (对期望角数值微分, 限幅)
      const qdDes = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) {
        qdDes[i] = M.clamp(M.wrapAngle(qDes[i] - this._prevQDes[i]) / dt, -6, 6);
      }
      this._prevQDes = qDes;
      const omega = 42; // 伺服带宽 rad/s
      for (let i = 0; i < 4; i++) {
        const J = A.jointInertia[i];
        const kp = J * omega * omega;
        const kd = 2 * 0.9 * J * omega;
        const e = M.wrapAngle(qDes[i] - this.q[i]);
        this._jointErr[i] = e;
        // 重力前馈 + 速度前馈 + PD
        const gFeed = i === 0 ? 0 : gravDes[i];
        let tau = kp * e + kd * (qdDes[i] - this.qd[i]) + gFeed;
        const tmax = A.jointTorqueMax[i];
        if (tau > tmax) tau = tmax; else if (tau < -tmax) tau = -tmax;
        this._jointTau[i] = tau;
        // 刚性关节动力学
        const qdd = (tau - grav[i] - A.jointDamping[i] * this.qd[i]) / J;
        this.qd[i] += qdd * dt;
        this.q[i] += this.qd[i] * dt;
      }
      // 正运动学 & 末端速度 (加入夹爪基座运动, 供物理计算相对速度/摩擦)
      const fk = this.fk(this.q);
      const vx = (fk.pos[0] - this._prevToolPos[0]) / dt;
      const vy = (fk.pos[1] - this._prevToolPos[1]) / dt;
      const vz = (fk.pos[2] - this._prevToolPos[2]) / dt;
      // 工具绕世界 Y 轴角速度: 物理朝向角 = -yaw
      const dyaw = M.wrapAngle(fk.yaw - this._prevYaw) / dt;
      this.toolVel = [vx, vy, vz];
      this.angVelY = -dyaw;
      this.toolPos = fk.pos;
      this.toolYaw = fk.yaw;
      this.toolAngle = fk.toolAngle;
      this._prevToolPos = fk.pos.slice();
      this._prevYaw = fk.yaw;
      this._syncToolToWorld(dt);
    }

    _syncToolToWorld(dt) {
      this.world.setTool(this.toolPos, this.toolYaw, this.toolVel, this.angVelY);
    }

    // ---------------- 力传感器 ----------------
    _updateSensors(dt) {
      const G = GRIP;
      const alpha = 1 - Math.exp(-dt / G.sensorTau);
      for (let f = 0; f < 2; f++) {
        // 传感器白噪声 (三角分布近似高斯)
        const n = (this._rng() + this._rng() + this._rng() - 1.5) * G.sensorNoise;
        this.noise[f] = n;
        const meas = Math.max(0, this._pendingRaw[f] + n);
        this.forceSensor[f] += (meas - this.forceSensor[f]) * alpha;
      }
    }

    get forceAvg() { return (this.forceSensor[0] + this.forceSensor[1]) * 0.5; }
    get gap() { return this.world.fingers[0].s + this.world.fingers[1].s; }

    // 物体保持所需的最小单指夹持力 (静摩擦平衡)
    get minGripForce() {
      const obj = this.world.cfg.object[this.objectType];
      return (obj.mass * this.world.cfg.gravity) / (2 * this.world.cfg.frictionGrip);
    }

    // ---------------- 状态机 ----------------
    _updateState(dt) {
      this.stateT += dt;
      if (this.manual) return; // 策略模式不使用脚本状态机
      const A = this.A;
      const pick = A.pick, place = this.place;
      const w = this.world;
      const sL = w.fingers[0].s, sR = w.fingers[1].s;
      const st = this.state;

      if (this.task === 'move') {
        this._updateMoveState(dt);
        return;
      }

      if (st === 'IDLE') {
        this.gripMode = 'pos';
        this.gripCmd = 'open';
        return;
      }
      if (st === 'OPEN') {
        this.gripMode = 'pos';
        this.gripCmd = 'open';
        if ((sL >= A.sOpen - 0.0015 && sR >= A.sOpen - 0.0015) || this.stateT > 0.9) {
          // 视觉定位: 读取物体实际水平中心, 保证夹爪对中
          this._pickCenter = { x: this.body.pos[0], z: this.body.pos[2] };
          this.planMove([this._pickCenter.x, A.preGraspY, this._pickCenter.z], 0.32, 0.7);
          this._enter('MOVE_ABOVE');
        }
        return;
      }
      if (st === 'MOVE_ABOVE') {
        if (!this.traj) {
          this.planMove([this._pickCenter.x, A.graspY, this._pickCenter.z], 0.13, 0.7);
          this._enter('DESCEND');
        }
        return;
      }
      if (st === 'DESCEND') {
        if (!this.traj) {
          this.gripMode = 'pos';
          this.gripCmd = 'close';
          this._enter('CLOSE');
        }
        return;
      }
      if (st === 'CLOSE') {
        this.gripMode = 'pos';
        this.gripCmd = 'close';
        const avg = this.forceAvg;
        const maxF = Math.max(this.forceSensor[0], this.forceSensor[1]);
        if (this.stateT > 0.08 && (avg > GRIP.contactThreshold || maxF > GRIP.contactThreshold * 1.5)) {
          // 切换到力控模式: 从当前接触力平滑加载到目标夹持力
          this.gripMode = 'force';
          this._forceI = [0, 0];
          this._rampStart = Math.max(avg, 0.3);
          this.forceDes = this._rampStart;
          this._enter('FORCE_RAMP');
        }
        return;
      }
      if (st === 'FORCE_RAMP') {
        this.gripMode = 'force';
        const ramp = M.minJerk(Math.min(1, this.stateT / GRIP.rampDur));
        this.forceDes = this._rampStart + (this.forceTarget - this._rampStart) * ramp;
        if (this.stateT >= GRIP.rampDur + GRIP.settleDur && !this.traj) {
          // 记录抓取时物体相对夹爪的竖直偏移, 用于打滑检测
          this.graspOffset = this.body.pos[1] - this.toolPos[1];
          this.slip = 0;
          this.slipping = false;
          this.planMove([this._pickCenter.x, A.liftY, this._pickCenter.z], 0.12, 0.8);
          this._enter('LIFT');
        }
        return;
      }
      if (st === 'LIFT') {
        this.gripMode = 'force';
        this.forceDes = this.forceTarget;
        if (!this.traj) {
          this.planMove([place.x, A.liftY, place.z], 0.22, 0.9);
          this._enter('TRANSPORT');
        }
        return;
      }
      if (st === 'TRANSPORT') {
        this.gripMode = 'force';
        this.forceDes = this.forceTarget;
        if (!this.traj) {
          this.planMove([place.x, A.graspY, place.z], 0.12, 0.8);
          this._enter('LOWER');
        }
        return;
      }
      if (st === 'LOWER') {
        this.gripMode = 'force';
        this.forceDes = this.forceTarget;
        if (!this.traj) {
          // 切换回位置模式张开夹爪释放物体
          this.gripMode = 'pos';
          this.gripCmd = 'open';
          this._enter('RELEASE');
        }
        return;
      }
      if (st === 'RELEASE') {
        this.gripMode = 'pos';
        this.gripCmd = 'open';
        if ((sL >= A.sOpen - 0.002 && sR >= A.sOpen - 0.002) || this.stateT > 1.0) {
          this.releaseCount++;
          this.planMove([place.x, A.preGraspY, place.z], 0.22, 0.7);
          this._enter('RETRACT');
        }
        return;
      }
      if (st === 'RETRACT') {
        if (!this.traj) {
          this.planMove(A.homeT, 0.30, 0.8);
          this._enter('HOME');
        }
        return;
      }
      if (st === 'HOME') {
        if (!this.traj) {
          this._enter('DONE');
          this.completed = true;
          this.running = false;
        }
        return;
      }
      if (st === 'DONE') {
        this.gripMode = 'pos';
        this.gripCmd = 'hold';
        return;
      }
      if (st === 'FAILED') {
        this.gripMode = 'pos';
        this.gripCmd = 'hold';
        return;
      }
    }

    // ---------------- 移动 (move) 任务状态机（v5：夹持拖动，支持全桌面任意方向） ----------------
    // 采用闭合力控夹爪夹住物体后沿 target→place 水平移动并释放（不抬起），
    // 因此不再受固定 +z 推动方向 / 夹爪朝向限制，可覆盖整个机械臂可达桌面区域。
    // 复用阶段名: OPEN(张开) → MOVE_ABOVE(移至上空) → DESCEND(下降) → CLOSE(闭合接触) →
    //            FORCE_RAMP(力控加载) → TRANSPORT(水平拖动到放置区) → RELEASE(释放) → RETRACT(抬起回收) → HOME → DONE
    _updateMoveState(dt) {
      const A = this.A;
      const w = this.world;
      const st = this.state;
      const sL = w.fingers[0].s, sR = w.fingers[1].s;
      const body = this.body;

      if (st === 'IDLE') {
        this.gripMode = 'pos';
        this.gripCmd = 'close';
        return;
      }
      if (st === 'OPEN') {
        this.gripMode = 'pos';
        this.gripCmd = 'open';
        if ((sL >= A.sOpen - 0.0015 && sR >= A.sOpen - 0.0015) || this.stateT > 0.9) {
          this._pickCenter = { x: body.pos[0], z: body.pos[2] };
          this.planMove([this._pickCenter.x, A.preGraspY, this._pickCenter.z], 0.32, 0.7);
          this._enter('MOVE_ABOVE');
        }
        return;
      }
      if (st === 'MOVE_ABOVE') {
        if (!this.traj) {
          this.planMove([this._pickCenter.x, A.graspY, this._pickCenter.z], 0.13, 0.7);
          this._enter('DESCEND');
        }
        return;
      }
      if (st === 'DESCEND') {
        if (!this.traj) {
          this.gripMode = 'pos';
          this.gripCmd = 'close';
          this._enter('CLOSE');
        }
        return;
      }
      if (st === 'CLOSE') {
        this.gripMode = 'pos';
        this.gripCmd = 'close';
        const avg = this.forceAvg;
        const maxF = Math.max(this.forceSensor[0], this.forceSensor[1]);
        if (this.stateT > 0.08 && (avg > GRIP.contactThreshold || maxF > GRIP.contactThreshold * 1.5)) {
          this.gripMode = 'force';
          this._forceI = [0, 0];
          this._rampStart = Math.max(avg, 0.3);
          this.forceDes = this._rampStart;
          this._enter('FORCE_RAMP');
        }
        return;
      }
      if (st === 'FORCE_RAMP') {
        this.gripMode = 'force';
        const ramp = M.minJerk(Math.min(1, this.stateT / GRIP.rampDur));
        this.forceDes = this._rampStart + (this.forceTarget - this._rampStart) * ramp;
        if (this.stateT >= GRIP.rampDur + GRIP.settleDur && !this.traj) {
          this.graspOffset = this.body.pos[1] - this.toolPos[1];
          this.slip = 0;
          this.slipping = false;
          this.planMove([this.place.x, A.graspY, this.place.z], 0.22, 0.9);
          this._enter('TRANSPORT');
        }
        return;
      }
      if (st === 'TRANSPORT') {
        this.gripMode = 'force';
        this.forceDes = this.forceTarget;
        if (!this.traj) {
          this.gripMode = 'pos';
          this.gripCmd = 'open';
          this._enter('RELEASE');
        }
        return;
      }
      if (st === 'RELEASE') {
        this.gripMode = 'pos';
        this.gripCmd = 'open';
        if ((sL >= A.sOpen - 0.002 && sR >= A.sOpen - 0.002) || this.stateT > 1.0) {
          this.releaseCount++;
          this.planMove([this.place.x, A.preGraspY, this.place.z], 0.22, 0.7);
          this._enter('RETRACT');
        }
        return;
      }
      if (st === 'RETRACT') {
        if (!this.traj) {
          this.planMove(A.homeT, 0.30, 0.8);
          this._enter('HOME');
        }
        return;
      }
      if (st === 'HOME') {
        if (!this.traj) {
          this._enter('DONE');
          this.completed = true;
          this.running = false;
        }
        return;
      }
      if (st === 'DONE' || st === 'FAILED') {
        this.gripMode = 'pos';
        this.gripCmd = 'hold';
        return;
      }
    }

    // ---------------- 夹爪控制器 ----------------
    _computeMotorForces(dt) {
      const G = GRIP;
      const fingers = this.world.fingers;
      const out = this.motorForce;
      for (let f = 0; f < 2; f++) {
        const fi = fingers[f];
        if (this.gripMode === 'pos') {
          let vDes = 0;
          if (this.gripCmd === 'target') {
            const err = this.gapTarget - fi.s;
            const maxSpd = err >= 0 ? G.openSpeed : G.approachSpeed;
            vDes = M.clamp(err * 30, -maxSpd, maxSpd);
          } else if (this.gripCmd === 'open') {
            vDes = fi.s >= this.A.sOpen - 0.0005 ? 0 : G.openSpeed;
          } else if (this.gripCmd === 'close') {
            vDes = fi.s <= 0.004 ? 0 : -G.approachSpeed;
          }
          let F = G.kv * (vDes - fi.v);
          if (F > G.fMaxApproach) F = G.fMaxApproach;
          if (F < -G.fMaxApproach) F = -G.fMaxApproach;
          out[f] = F; // 正 = 张开, 负 = 夹紧
        } else {
          // 力控模式: 力前馈 + PI 反馈 (误差 > 0 表示需要加大夹紧力)
          const Fm = this.forceSensor[f];
          const e = this.forceDes - Fm;
          let I = this._forceI[f] + e * dt;
          if (I > G.iLimit) I = G.iLimit; else if (I < -G.iLimit) I = -G.iLimit;
          this._forceI[f] = I;
          let Fclose = this.forceDes + G.kpF * e + G.kiF * I;
          if (Fclose < 0) Fclose = 0;
          if (Fclose > G.fMaxForce) Fclose = G.fMaxForce;
          out[f] = -Fclose;
        }
      }
      return out;
    }

    // ---------------- 抓取后处理: 打滑检测 / 失败判定 ----------------
    _postStep() {
      if (!this.body) return;
      const st = this.state;
      const holding = st === 'LIFT' || st === 'TRANSPORT' || st === 'LOWER' || st === 'FORCE_RAMP';
      if (this.task === 'pick' && holding && this.gripMode === 'force' && (st === 'LIFT' || st === 'TRANSPORT' || st === 'LOWER')) {
        const rel = this.body.pos[1] - this.toolPos[1];
        const slip = this.graspOffset - rel; // 正 = 相对夹爪下滑
        this.slip = Math.max(0, slip);
        if (this.slip > this.maxSlip) this.maxSlip = this.slip;
        this.slipping = this.slip > 0.0035;
        const objCfg = this.world.cfg.object[this.objectType];
        const restY = this.body.shape === 'box' ? objCfg.halfY : objCfg.height * 0.5;
        const onTableAgain = this.body.pos[1] < restY + 0.012 && this.toolPos[1] > 0.10;
        if (this.slip > 0.055 || onTableAgain || this.body.pos[1] < -0.25) {
          this.failed = true;
          this.running = false;
          this.failReason = this.forceTarget < this.minGripForce * 1.12
            ? `夹持力不足: 目标 ${this.forceTarget.toFixed(1)} N 单指 < 摩擦所需 ${this.minGripForce.toFixed(1)} N, 物体打滑滑落`
            : '物体异常滑落';
          this.failPhase = st;
          this.traj = null;
          this.tDes = this.toolPos.slice();
          this._enter('FAILED');
        }
      }
      // 力跟踪误差统计 (力控阶段)
      if (this.gripMode === 'force' && (st === 'FORCE_RAMP' || st === 'LIFT' || st === 'TRANSPORT' || st === 'LOWER')) {
        const err = Math.abs(this.forceAvg - this.forceDes);
        if (st !== 'FORCE_RAMP' && err > this.maxForceError) this.maxForceError = err;
      }
    }

    // ---------------- 单步推进 (固定步长 dt) ----------------
    step(dt) {
      this.time += dt;
      this._updateSensors(dt);
      this._updateState(dt);
      this._computeMotorForces(dt);
      this._updateArm(dt);
      const res = this.world.step(dt, this.motorForce);
      this._pendingRaw[0] = res.sensorRaw[0];
      this._pendingRaw[1] = res.sensorRaw[1];
      this.lastContactCount = res.contactCount;
      this._postStep();
    }
  }

  root.Robot = { Simulator, ARM, GRIP, PHASES, PHASE_INDEX };
})(typeof window !== 'undefined' ? window : globalThis);

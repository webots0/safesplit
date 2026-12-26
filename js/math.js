/* ============================================================
 * math.js — 轻量 3D 向量 / 四元数工具 (无依赖, 浏览器 & Node 通用)
 * 向量一律用 [x, y, z] 数组, 四元数用 [x, y, z, w]
 * ============================================================ */
(function (root) {
  'use strict';

  const M = {};

  // ---------- 向量 ----------
  M.v3 = (x = 0, y = 0, z = 0) => [x, y, z];
  M.add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  M.sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  M.scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  M.dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  M.cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  M.len = (a) => Math.hypot(a[0], a[1], a[2]);
  M.len2 = (a) => a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  M.norm = (a) => {
    const l = Math.hypot(a[0], a[1], a[2]);
    return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0];
  };
  M.lerp = (a, b, t) => [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
  M.dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  M.clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

  // ---------- 四元数 ----------
  M.qIdentity = () => [0, 0, 0, 1];
  M.qFromAxisAngle = (axis, angle) => {
    const a = M.norm(axis);
    const h = angle * 0.5;
    const s = Math.sin(h);
    return [a[0] * s, a[1] * s, a[2] * s, Math.cos(h)];
  };
  M.qFromYaw = (yaw) => {
    // 绕世界 +Y 轴旋转 yaw (右手定则)
    const h = yaw * 0.5;
    return [0, Math.sin(h), 0, Math.cos(h)];
  };
  M.qMul = (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
  M.qConj = (q) => [-q[0], -q[1], -q[2], q[3]];
  M.qNorm = (q) => {
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
  };
  // 用四元数旋转向量 v' = q v q*
  M.qRotate = (q, v) => {
    const [x, y, z, w] = q;
    const ix = w * v[0] + y * v[2] - z * v[1];
    const iy = w * v[1] + z * v[0] - x * v[2];
    const iz = w * v[2] + x * v[1] - y * v[0];
    const iw = -x * v[0] - y * v[1] - z * v[2];
    return [
      ix * w + iw * -x + iy * -z - iz * -y,
      iy * w + iw * -y + iz * -x - ix * -z,
      iz * w + iw * -z + ix * -y - iy * -x,
    ];
  };
  // 按角速度 ω 积分姿态: q' = q + 0.5 * (ω四元数) * q * dt
  M.qIntegrate = (q, omega, dt) => {
    const [wx, wy, wz] = omega;
    const [qx, qy, qz, qw] = q;
    const hx = 0.5 * dt;
    const dx = hx * (wx * qw + wy * qz - wz * qy);
    const dy = hx * (wy * qw + wz * qx - wx * qz);
    const dz = hx * (wz * qw + wx * qy - wy * qx);
    const dw = hx * (-wx * qx - wy * qy - wz * qz);
    return M.qNorm([qx + dx, qy + dy, qz + dz, qw + dw]);
  };

  // ---------- 轨迹 / 工具 ----------
  // 五次多项式 (最小加加速度) 归一化: s(0)=0, s(1)=1
  M.minJerk = (t) => {
    const x = M.clamp(t, 0, 1);
    return x * x * x * (10 - 15 * x + 6 * x * x);
  };
  M.wrapAngle = (a) => {
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    return a;
  };
  // 可复现的伪随机数 (mulberry32)
  M.makeRng = (seed) => {
    let a = seed >>> 0;
    return () => {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  root.M = M;
})(typeof window !== 'undefined' ? window : globalThis);

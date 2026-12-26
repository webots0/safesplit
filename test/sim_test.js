/* 无头仿真测试: node test/sim_test.js */
require('../js/math.js');
require('../js/physics.js');
require('../js/robot.js');
const { Simulator, PHASES } = globalThis.Robot;

function runCase(name, objectType, forceTarget, maxTime = 22) {
  const sim = new Simulator({ objectType, forceTarget });
  const dt = 1 / 240;
  const prevState = { s: '' };
  let log = [];
  let maxForce = 0, forceAtHold = [], maxArmErr = 0, tDone = null;
  sim.start();
  let t = 0;
  for (let i = 0; i < Math.round(maxTime / dt); i++) {
    // 200Hz? 这里直接 240Hz
    sim.step(dt);
    t += dt;
    if (sim.state !== prevState.s) {
      log.push(`${t.toFixed(2)}s ${sim.state} force=${sim.forceAvg.toFixed(2)} gap=${(sim.gap*1000).toFixed(1)}mm toolY=${sim.toolPos[1].toFixed(3)} objY=${sim.body.pos[1].toFixed(3)} slip=${(sim.slip*1000).toFixed(1)}mm`);
      prevState.s = sim.state;
    }
    const err = Math.max(...sim._jointErr.map(Math.abs));
    if (err > maxArmErr) maxArmErr = err;
    if (sim.state === 'LIFT' || sim.state === 'TRANSPORT') {
      maxForce = Math.max(maxForce, sim.forceAvg);
      if (sim.stateT > 0.1 && sim.stateT < sim.stateT - 0) forceAtHold.push(sim.forceAvg);
    }
    if (sim.state === 'DONE' || sim.state === 'FAILED') { tDone = t; break; }
  }
  const objCfg = sim.world.cfg.object[objectType];
  const restY = objectType === 'box' ? objCfg.halfY : objCfg.height * 0.5;
  const out = {
    name,
    finalState: sim.state,
    t: tDone !== null ? +tDone.toFixed(2) : null,
    forceAvgSettled: +sim.forceAvg.toFixed(2),
    forceMaxHolding: +maxForce.toFixed(2),
    slipMaxMM: +(sim.maxSlip * 1000).toFixed(2),
    objPos: sim.body.pos.map(v => +v.toFixed(4)),
    objRestY: +restY.toFixed(4),
    objQuat: sim.body.quat.map(v => +v.toFixed(3)),
    toolPos: sim.toolPos.map(v => +v.toFixed(4)),
    gapMM: +(sim.gap * 1000).toFixed(2),
    maxArmJointErrDeg: +(maxArmErr * 180 / Math.PI).toFixed(4),
    maxForceError: +sim.maxForceError.toFixed(3),
    failReason: sim.failReason,
  };
  console.log('\n=== ' + name + ' ===');
  console.log(log.join('\n'));
  console.log(JSON.stringify(out, null, 2));
  return out;
}

runCase('cube 8N', 'cube', 8);
runCase('cylinder 8N', 'cylinder', 8);
runCase('cube 1.5N (expected slip)', 'cube', 1.5);

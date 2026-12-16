/** Dense linear algebra, binary and multiclass logistic regression, metrics and CV splitting. */

export function toDense(sparse, dim) {
  const vector = new Float64Array(dim);
  for (const [index, value] of sparse) vector[index] = value;
  return vector;
}

export function dot(a, b) {
  let sum = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i += 1) sum += a[i] * b[i];
  return sum;
}

export function sigmoid(z) {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((value) => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

function adamStep(params, grads, state, lr, step) {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  for (let i = 0; i < params.length; i += 1) {
    state.m[i] = beta1 * state.m[i] + (1 - beta1) * grads[i];
    state.v[i] = beta2 * state.v[i] + (1 - beta2) * grads[i] * grads[i];
    const mHat = state.m[i] / (1 - Math.pow(beta1, step));
    const vHat = state.v[i] / (1 - Math.pow(beta2, step));
    params[i] -= lr * mHat / (Math.sqrt(vHat) + eps);
  }
}

/** L2-regularized binary logistic regression trained with full-batch Adam. X: array of Float64Array. */
export function trainBinaryLogReg(X, y, { l2 = 0.02, lr = 0.05, iterations = 700, positiveWeight = 1 } = {}) {
  if (X.length === 0) throw new Error("No training rows");
  const dim = X[0].length;
  const n = X.length;
  const w = new Float64Array(dim);
  let b = 0;
  const stateW = { m: new Float64Array(dim), v: new Float64Array(dim) };
  const stateB = { m: new Float64Array(1), v: new Float64Array(1) };
  const positives = y.reduce((sum, value) => sum + value, 0);
  b = Math.log((positives + 0.5) / (n - positives + 0.5));
  for (let step = 1; step <= iterations; step += 1) {
    const gradW = new Float64Array(dim);
    let gradB = 0;
    for (let i = 0; i < n; i += 1) {
      const p = sigmoid(dot(w, X[i]) + b);
      const weight = y[i] === 1 ? positiveWeight : 1;
      const err = (p - y[i]) * weight;
      gradB += err;
      const row = X[i];
      for (let j = 0; j < dim; j += 1) if (row[j] !== 0) gradW[j] += err * row[j];
    }
    for (let j = 0; j < dim; j += 1) gradW[j] = gradW[j] / n + l2 * w[j];
    gradB /= n;
    adamStep(w, gradW, stateW, lr, step);
    // Bias update without L2.
    stateB.m[0] = 0.9 * stateB.m[0] + 0.1 * gradB;
    stateB.v[0] = 0.999 * stateB.v[0] + 0.001 * gradB * gradB;
    b -= lr * (stateB.m[0] / (1 - Math.pow(0.9, step))) / (Math.sqrt(stateB.v[0] / (1 - Math.pow(0.999, step))) + 1e-8);
  }
  return { weights: w, bias: b };
}

export function predictBinary(model, x) {
  return sigmoid(dot(model.weights, x) + model.bias);
}

/** L2-regularized multinomial logistic regression. labels are integers 0..K-1. */
export function trainMulticlassLogReg(X, labels, classes, { l2 = 0.02, lr = 0.05, iterations = 700 } = {}) {
  if (X.length === 0) throw new Error("No training rows");
  const dim = X[0].length;
  const n = X.length;
  const weights = classes.map(() => new Float64Array(dim));
  const bias = new Float64Array(classes.length);
  const stateW = classes.map(() => ({ m: new Float64Array(dim), v: new Float64Array(dim) }));
  const stateB = { m: new Float64Array(classes.length), v: new Float64Array(classes.length) };
  for (let step = 1; step <= iterations; step += 1) {
    const gradW = classes.map(() => new Float64Array(dim));
    const gradB = new Float64Array(classes.length);
    for (let i = 0; i < n; i += 1) {
      const logits = classes.map((_, k) => dot(weights[k], X[i]) + bias[k]);
      const probs = softmax(logits);
      for (let k = 0; k < classes.length; k += 1) {
        const err = probs[k] - (labels[i] === k ? 1 : 0);
        gradB[k] += err;
        const row = X[i];
        for (let j = 0; j < dim; j += 1) if (row[j] !== 0) gradW[k][j] += err * row[j];
      }
    }
    for (let k = 0; k < classes.length; k += 1) {
      for (let j = 0; j < dim; j += 1) gradW[k][j] = gradW[k][j] / n + l2 * weights[k][j];
      gradB[k] /= n;
      adamStep(weights[k], gradW[k], stateW[k], lr, step);
    }
    adamStep(bias, gradB, stateB, lr, step);
  }
  return { weights, bias };
}

export function predictMulticlass(model, x) {
  const logits = model.weights.map((row, k) => dot(row, x) + model.bias[k]);
  return softmax(logits);
}

export function binaryMetrics(yTrue, yPred, scores) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i] === 1 && yPred[i] === 1) tp += 1;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp += 1;
    else if (yTrue[i] === 0 && yPred[i] === 0) tn += 1;
    else fn += 1;
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const total = tp + fp + tn + fn;
  return {
    tp, fp, tn, fn,
    accuracy: total ? (tp + tn) / total : 0,
    balanced_accuracy: (recall + specificity) / 2,
    precision, recall, specificity, f1,
    roc_auc: scores ? rocAuc(yTrue, scores) : null,
    average_precision: scores ? averagePrecision(yTrue, scores) : null,
  };
}

export function rocAuc(yTrue, scores) {
  const positives = [];
  const negatives = [];
  for (let i = 0; i < yTrue.length; i += 1) (yTrue[i] === 1 ? positives : negatives).push(scores[i]);
  if (!positives.length || !negatives.length) return 0.5;
  let wins = 0;
  for (const p of positives) for (const n of negatives) {
    if (p > n) wins += 1;
    else if (p === n) wins += 0.5;
  }
  return wins / (positives.length * negatives.length);
}

export function averagePrecision(yTrue, scores) {
  const order = scores.map((score, index) => ({ score, label: yTrue[index] })).sort((a, b) => b.score - a.score);
  const positives = order.filter((item) => item.label === 1).length;
  if (!positives) return 0;
  let tp = 0;
  let precisionSum = 0;
  for (let i = 0; i < order.length; i += 1) {
    if (order[i].label === 1) {
      tp += 1;
      precisionSum += tp / (i + 1);
    }
  }
  return precisionSum / positives;
}

export function multiclassMetrics(yTrue, yPred, classCount) {
  const confusion = Array.from({ length: classCount }, () => new Array(classCount).fill(0));
  for (let i = 0; i < yTrue.length; i += 1) confusion[yTrue[i]][yPred[i]] += 1;
  const perClass = [];
  for (let k = 0; k < classCount; k += 1) {
    const tp = confusion[k][k];
    const support = confusion[k].reduce((a, b) => a + b, 0);
    const predicted = confusion.reduce((sum, row) => sum + row[k], 0);
    const precision = predicted ? tp / predicted : 0;
    const recall = support ? tp / support : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    perClass.push({ precision, recall, f1, support });
  }
  const total = yTrue.length;
  const correct = yTrue.reduce((sum, value, index) => sum + (value === yPred[index] ? 1 : 0), 0);
  const present = perClass.filter((row) => row.support > 0);
  return {
    accuracy: total ? correct / total : 0,
    macro_f1: present.length ? present.reduce((sum, row) => sum + row.f1, 0) / present.length : 0,
    per_class: perClass,
    confusion,
  };
}

/** Deterministic PRNG (mulberry32) so CV repeats are reproducible. */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle(items, random = Math.random) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

/** Stratified k-fold indices. Rows with identical label are balanced across folds. */
export function stratifiedFolds(labels, k, seed = 1) {
  const random = rng(seed);
  const byLabel = new Map();
  labels.forEach((label, index) => {
    if (!byLabel.has(label)) byLabel.set(label, []);
    byLabel.get(label).push(index);
  });
  const folds = Array.from({ length: k }, () => []);
  for (const indices of byLabel.values()) {
    const shuffled = shuffle(indices, random);
    shuffled.forEach((index, position) => folds[position % k].push(index));
  }
  return folds.map((fold) => fold.sort((a, b) => a - b));
}

export function leaveOneOutFolds(count) {
  return Array.from({ length: count }, (_, index) => [index]);
}

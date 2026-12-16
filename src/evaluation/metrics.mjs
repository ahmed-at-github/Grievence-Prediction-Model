export function scoreCategories(rows, predictions, classes) {
  const perClass = classes.map((name) => {
    let tp = 0, fp = 0, fn = 0;
    rows.forEach((row, index) => {
      const actual = row.categories.includes(name);
      const predicted = predictions[index].includes(name);
      if (actual && predicted) tp += 1;
      else if (!actual && predicted) fp += 1;
      else if (actual) fn += 1;
    });
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    return { name, support: tp + fn, tp, fp, fn, precision, recall, f1: precision + recall ? 2 * precision * recall / (precision + recall) : 0 };
  });
  const totals = perClass.reduce((acc, row) => ({ tp: acc.tp + row.tp, fp: acc.fp + row.fp, fn: acc.fn + row.fn }), { tp: 0, fp: 0, fn: 0 });
  const microPrecision = totals.tp + totals.fp ? totals.tp / (totals.tp + totals.fp) : 0;
  const microRecall = totals.tp + totals.fn ? totals.tp / (totals.tp + totals.fn) : 0;
  const exactMatch = rows.filter((row, index) =>
    classes.every((name) => row.categories.includes(name) === predictions[index].includes(name))).length / rows.length;
  return { exact_match_accuracy: exactMatch, micro_precision: microPrecision, micro_recall: microRecall,
    micro_f1: microPrecision + microRecall ? 2 * microPrecision * microRecall / (microPrecision + microRecall) : 0,
    macro_f1: perClass.reduce((sum, item) => sum + item.f1, 0) / perClass.length, per_class: perClass };
}

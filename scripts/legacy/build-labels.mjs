// Authoring tool for data/labels.jsonl and data/labels-review.csv.
// The label table below is an analyst review of all 90 candidate posts
// (2026-12-15). It is a first-pass proposal, not gold-standard human annotation:
// every row carries confidence and needs_review flags for a human reviewer.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const sourcePath = resolve(root, "data/source/candidates.jsonl");

// 1-based index -> [is_problem (1/0), category or null, confidence, needs_review (0/1), note]
const T = {
  1: [0, null, "high", 0, "Congratulations on an appointment."],
  2: [1, "Academic", "high", 0, "Outgoing student: TER shows an error; asks for a solution."],
  3: [0, null, "high", 0, "Farewell event report."],
  4: [0, null, "high", 0, "Festival stall promotion."],
  5: [0, null, "high", 0, "Wall magazine / art post."],
  6: [0, null, "high", 0, "Competition result celebration."],
  7: [0, null, "high", 0, "Public statement that a misunderstanding was resolved; apology."],
  8: [0, "Lost and found", "high", 0, "Found a small amount of money; owner asked to claim."],
  9: [0, null, "high", 0, "Random banter with no request."],
  10: [0, null, "high", 0, "Festival video caption."],
  11: [0, null, "high", 0, "Club meeting report."],
  12: [0, null, "high", 0, "Debate competition announcement."],
  13: [0, null, "low", 1, "Vague insult ('biggest cheat'); no context or request."],
  14: [1, "Administration", "high", 0, "Questions why politically affiliated people are allowed to run campus events and use the auditorium."],
  15: [0, "Lost and found", "high", 0, "Lost wallet on a bus; asks finder to deposit at transport office."],
  16: [0, null, "low", 1, "One-line justice advocacy for Maysha Musferat; no specific request."],
  17: [0, null, "high", 0, "Seminar news report."],
  18: [0, null, "high", 0, "Congratulations to newly selected students."],
  19: [0, null, "high", 0, "Cricket tournament report."],
  20: [0, null, "high", 0, "Call for authors to place books at a festival stall."],
  21: [0, null, "high", 0, "Admission test results notice."],
  22: [0, null, "high", 0, "Transport app appreciation/promotion."],
  23: [0, null, "high", 0, "Welcome to a new department chairman."],
  24: [0, null, "high", 0, "Congratulations to a new chairman."],
  25: [0, null, "high", 0, "Bus appreciation post."],
  26: [0, null, "high", 0, "Sports finale recap."],
  27: [0, null, "high", 0, "Help desk activity report."],
  28: [0, null, "high", 0, "Photo caption."],
  29: [0, null, "medium", 0, "National justice march and political demands; not a university service complaint."],
  30: [0, null, "high", 0, "Admission test seating notice."],
  31: [1, "Transportation", "high", 0, "Complaint about theft of a newly bought item on a university bus."],
  32: [0, "Lost and found", "high", 0, "Found money in the library; asks owner to comment."],
  33: [0, "Lost and found", "high", 0, "Found a neckband near a department."],
  34: [0, null, "high", 0, "Asks whether any senior works at the court; general query."],
  35: [0, null, "high", 0, "Cricket match schedule."],
  36: [0, null, "high", 0, "Magazine website launch announcement."],
  37: [0, null, "high", 0, "Report of a talk."],
  38: [0, null, "high", 0, "Conference announcement."],
  39: [0, null, "high", 0, "Football team announcement."],
  40: [0, null, "high", 0, "Conference mention."],
  41: [1, "Transportation", "high", 0, "Power bank and cable stolen from a bag on a university-route bus; long complaint."],
  42: [0, "Lost and found", "high", 0, "Found AirPods at a bus stand."],
  43: [0, null, "low", 1, "Only 'payment notice'; no context."],
  44: [0, null, "high", 0, "Cricket tournament opening report."],
  45: [0, "Lost and found", "high", 0, "Lost wallet on a bus; asks if anyone found it."],
  46: [0, null, "high", 0, "Event promotion."],
  47: [0, null, "high", 0, "Event registration promotion."],
  48: [0, null, "high", 0, "Cricket match promotion."],
  49: [0, null, "high", 0, "External online program advertisement."],
  50: [0, null, "high", 0, "Photo caption."],
  51: [0, null, "medium", 0, "Observation about a road collision; news, not a request to the university."],
  52: [0, null, "high", 0, "Festival stall promotion."],
  53: [0, null, "high", 0, "Reflection about a long bus commute."],
  54: [1, "IT infrastructure", "medium", 1, "Asks whether bKash payment on the website is active; possible payment-system issue."],
  55: [0, null, "high", 0, "Cultural competition schedule."],
  56: [0, null, "high", 0, "Award ceremony announcement."],
  57: [0, null, "high", 0, "Photo caption."],
  58: [0, null, "high", 0, "Congratulations to an alumnus."],
  59: [0, "Lost and found", "high", 0, "Found a wallet on a bus; owner asked to contact."],
  60: [0, null, "high", 0, "Question about booking a festival stall; not a grievance."],
  61: [0, "Lost and found", "high", 0, "Lost a bag with a university ID card on a bus."],
  62: [1, "Administration", "high", 0, "Female students' access to the library in the male zone; asks for a separate library and fair access."],
  63: [0, null, "high", 0, "Photo tribute."],
  64: [1, "Administration", "high", 0, "Repeated thefts (umbrellas from the mosque, phones, wallets); campus security complaint."],
  65: [1, "Administration", "high", 0, "ANABIN status H+/H- and degree recognition; asks the university to clarify and act."],
  66: [0, null, "high", 0, "Photo caption."],
  67: [0, "Lost and found", "high", 0, "Bag left on bus 27; deposited at the female hostel office."],
  68: [1, "Administration", "high", 0, "Demands justice for the Maysha road accident and student safety measures."],
  69: [0, null, "high", 0, "One-word caption."],
  70: [0, null, "low", 1, "No context."],
  71: [1, "Administration", "high", 0, "New male-campus entry rule requiring a coordinator permission letter; also mentions buses, facilities and labs."],
  72: [0, null, "high", 0, "Asks for a madrasa recommendation; general query."],
  73: [0, null, "high", 0, "Halftime sports update."],
  74: [0, null, "high", 0, "Short caption."],
  75: [0, null, "high", 0, "Indoor games inauguration report."],
  76: [0, null, "high", 0, "Short caption."],
  77: [1, "Administration", "high", 0, "Unequal facilities and access for female students: labs, lab equipment, library permission after 10am."],
  78: [0, null, "medium", 0, "Mourning/reflection about Maysha Musferat; no explicit request."],
  79: [0, null, "high", 0, "Team achievement post."],
  80: [1, "Administration", "high", 0, "Inequality between male and female campus facilities; library access, common room, buses."],
  81: [0, null, "high", 0, "Sports update."],
  82: [1, "Financial", "high", 0, "Dues and certificate collection; online bKash payment not working."],
  83: [1, "Academic", "high", 0, "Pre-registration courses GEED 3503 and URED 3604 not showing for 5th/6th semester."],
  84: [0, null, "high", 0, "Religious/nature essay."],
  85: [0, null, "high", 0, "Religious quote."],
  86: [0, null, "high", 0, "Sports caption."],
  87: [0, null, "high", 0, "Cricket tournament invitation."],
  88: [0, null, "high", 0, "Admission announcement."],
  89: [0, null, "high", 0, "Sports hype post."],
  90: [0, null, "high", 0, "Congratulations to a new chairman."],
};

const rows = readFileSync(sourcePath, "utf8").split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
if (rows.length !== 90) throw new Error(`Expected 90 source rows, found ${rows.length}`);

const labels = rows.map((row, index) => {
  const [isProblem, category, confidence, needsReview, note] = T[index + 1];
  return {
    index: index + 1,
    id: row.id,
    content_hash: row.content_hash,
    is_problem: Boolean(isProblem),
    category: category ?? null,
    confidence,
    needs_review: Boolean(needsReview),
    reviewer_note: note,
    label_source: "agent_review_v1",
  };
});

const outPath = resolve(root, "data/labels.jsonl");
writeFileSync(outPath, labels.map((row) => JSON.stringify(row)).join("\n") + "\n");

function csvCell(value) {
  const text = value === null || value === undefined ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}
const header = ["index", "id", "is_problem", "category", "confidence", "needs_review", "reviewer_note", "text"];
const csvRows = labels.map((label) => {
  const source = rows[label.index - 1];
  return [label.index, label.id, label.is_problem, label.category ?? "", label.confidence, label.needs_review, label.reviewer_note, source.text.replace(/\s+/g, " ").trim()].map(csvCell).join(",");
});
writeFileSync(resolve(root, "data/labels-review.csv"), [header.join(","), ...csvRows].join("\r\n") + "\r\n");

const positives = labels.filter((row) => row.is_problem);
const byCategory = {};
for (const row of positives) byCategory[row.category] = (byCategory[row.category] ?? 0) + 1;
console.log(JSON.stringify({ total: labels.length, positives: positives.length, negatives: labels.length - positives.length, categories: byCategory, needs_review: labels.filter((row) => row.needs_review).length }, null, 2));

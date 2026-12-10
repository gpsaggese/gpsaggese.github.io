// Plain-language explanations, shown behind a "What does this mean?" button next to each step.
import { el } from "./dom.js";

export const TERMS = {
  parse: [
    "The parser reads the Markdown file and splits it at its headings. These records use three sections: Decision (what was decided), Rationale (why) and Approach (how).",
    "Nothing is guessed. A missing section is recorded as missing. These records have no status line, so status stays empty rather than being invented.",
  ],
  link: [
    "A decision names things in the code: classes, modules, paths. The linker looks each name up in the repository at the pinned commit. If a class called AssetIndex exists, the decision is linked to that file.",
    "It matches names only, and doesn't understand the sentence around them. A name mentioned in passing, or in a sentence saying something stays unchanged, still creates a link. That's why it finds most of the right files but also some wrong ones.",
  ],
  accuracy: [
    "A person wrote a draft list of which files each decision really governs. Precision is how many of the linked files are on that list. Recall is how many of the listed files were found.",
    "These labels are drafts and nobody else has reviewed them yet.",
  ],
  adrcommit: [
    "A second idea was to link a decision to the files changed in the commit that added it. In this repository, decisions are merged in documentation-only commits, separately from the code, so this idea finds nothing.",
  ],
  dead: [
    "A name the record mentions that existed in the repository's history but is gone at the pinned commit.",
    "For a decision about removing something, that is expected: the decision was carried out. For any other decision, it may mean the text is out of date.",
  ],
  external: [
    "A name that never appears in this repository's code, such as a library class or a general term. It can't be linked.",
  ],
  graph: [
    "Decisions and files form a graph. A decision governs the files it links to. It references other decisions it points to, and it may replace (supersede) part of an older one.",
    "A replacement can be partial: one sentence of the older record is overruled, and the rest still stands. Two decisions that govern the same file are connected through it.",
  ],
  staleness: [
    "How much the code a decision governs has changed since the decision was written. The score is the number of commits touching that code, divided by 1 plus the number of times the record itself was edited.",
    "A high score means a lot has happened in that code, so the decision is worth re-reading. It is a ranking, not a verdict: those commits may be the decision being implemented, and records with more linked files collect more commits.",
    "Shared build files (such as the root dependency list) are left out, because nearly every commit touches them. A decision with no linked code gets no score at all, which is different from a score of 0.0.",
  ],
  chunk: [
    "Search works on pieces of text, not whole files. Records are cut by section (Decision, Rationale, Approach), and long sections are split further. Code is cut by method.",
    "Two sets exist for records: sections (used by B3 and B4) and fixed-size windows over the whole record (used by B1 and B2).",
  ],
  search: [
    "Keyword search (BM25) rewards exact words, so it finds identifiers and file names. Vector search (embeddings) finds text with a similar meaning. Rank fusion combines the two lists, so an item near the top of both wins.",
  ],
  route: [
    "The router decides where to look. Adr means the decision records, for questions about reasons. Code means the source files, for where or how. Graph means a direct lookup of which decisions govern a file, with no LLM.",
    "Rules come first, using words in the question. If no rule fits, the LLM chooses.",
  ],
  expand: [
    "After searching, the system adds context a plain search would miss: records linked by a supersede or a reference, code files linked to the retrieved records, and notes saying a statement was replaced.",
    "The context is limited to about 6,000 tokens. When it's over, code is dropped first.",
  ],
  answer: [
    "The LLM sees the question and the context only, and must cite source IDs in square brackets. If the context doesn't contain the reason, it must reply with a fixed phrase, which the system turns into an abstention.",
  ],
  verify: [
    "Each sentence is checked twice. Its citation must be a source the model was actually given. Then a small local model judges whether the cited text implies the sentence. That score is called entailment, from 0 to 1.",
    "Sentences below the threshold are removed. In this prototype the check rejects some correct sentences, especially ones that combine several passages or state a cause.",
  ],
  warnings: [
    "Warnings are added by the system, not the LLM, so the model can't leave them out.",
    "Stale means the linked code changed a lot. A dead name means the record mentions something that no longer exists. No linked code means there's no score to show. A replaced statement means a newer decision overrules part of what the answer relied on.",
  ],
  gap: [
    "Complexity is how many branches the code in a module has. Coverage is the share of its files that some decision governs. The gap is complexity × (1 − coverage): complex code that no recorded decision explains.",
    "Only 10 of the repository's 113 decision records are indexed here, so most modules look uncovered. This shows how the mechanism works. It says little about the real documentation.",
  ],
  configs: [
    "B0 is plain search over the README and code. Each later configuration adds one layer: B1 adds the decision records, B2 adds links to code and the router, B3 adds decision awareness (supersedes, references, warnings), B4 adds the citation check.",
  ],
};

export function explain(key, title = "What does this mean?") {
  return el("details", { class: "explain" }, el("summary", { text: title }), (TERMS[key] || []).map((p) => el("p", { text: p })));
}

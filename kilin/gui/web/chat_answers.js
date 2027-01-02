/**
 * Answers that quote or list earlier questions, and what KíLín remembers.
 *
 * The core puts them together from saved turns and saves a reference for each
 * quote and each list item. This controller makes links of them and offers to
 * answer the question from the documents instead. It changes no text.
 */
"use strict";

// Stands between a question and what came out of it.
const ANSWER_ARROW = " \u2192 ";

class ChatAnswers {
  /**
   * Prepare the answers of all chats.
   *
   * @param page What the answers need from the page: ``open(reference)`` goes
   *   to an earlier question; ``day(timestamp)`` formats its day; ``ask(item)``
   *   asks the question of a turn again, from the documents; ``idle()`` tells
   *   whether that is possible; ``turns()`` lists the turns on screen, each
   *   with its ``element`` and saved ``turn``.
   */
  constructor(page) {
    this.page = page;
  }

  /**
   * Complete a rendered answer.
   *
   * @param answer Element of the whole answer.
   * @param body Its rendered text.
   * @param item Conversation article of the turn.
   * @param turn Saved turn.
   */
  show(answer, body, item, turn) {
    const about = turn.parameters?.about_chat;
    if (turn.parameters?.from_documents) this.answered(turn.question);
    if (!about) return;
    const references = turn.parameters.chat_references || [];
    const items = [...body.querySelectorAll("li")];
    body.classList.add("chat-answer");
    if (about.kind === "topic") {
      // What KíLín always remembers about the topic stands above the quotes.
      // Items below it can also belong to an answer that is quoted.
      const remembered = references.filter((item) => item.remembered);
      this.lines(body, items.slice(0, remembered.length), remembered);
      this.quotes(body, references.filter((item) => !item.remembered), turn.answer);
    } else this.lines(body, items, references);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chat-answer-documents";
    button.textContent = "Answer from the documents instead";
    button.disabled = !this.page.idle();
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      if (this.page.idle()) this.page.ask(item);
    });
    answer.append(button);
  }

  /**
   * Take back the offer where the documents have answered the question.
   *
   * @param question Question of the new answer.
   */
  answered(question) {
    for (const { element, turn } of this.page.turns()) {
      if (turn.question !== question) continue;
      element.querySelector(".chat-answer-documents")?.classList.add("hidden");
    }
  }

  /**
   * Make a link to an earlier question of what stands in an element.
   *
   * @param element Element that gets the link.
   * @param parts Its content.
   * @param reference Saved reference to the turn.
   */
  link(element, parts, reference) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chat-answer-link";
    button.title = "Go to this question";
    button.append(...parts);
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      this.page.open(reference);
    });
    element.replaceChildren(button);
  }

  /**
   * Link the place above each quote, add its day, and show the user's words
   * as they were written, not what Markdown makes of them. Link the items of
   * the list of what the user told later, which is the last one.
   *
   * @param body Rendered answer.
   * @param references One reference for each quote, then one for each item.
   * @param text Saved answer.
   */
  quotes(body, references, text) {
    const words = text.split("\n\n").filter((part) => part.startsWith(">"));
    const parts = [...body.children];
    const quotes = parts.filter((part) => part.nodeName === "BLOCKQUOTE");
    const later = references.slice(quotes.length);
    const list = later.length
      ? parts.filter((part) => part.nodeName === "UL").pop() : null;
    later.forEach((reference, index) => {
      const line = list?.children[index];
      if (line) this.link(line, [...line.childNodes], reference);
    });
    // The title of this list, or the last line of the answer.
    const end = list ? parts.indexOf(list) - 1 : parts.length - 1;
    quotes.forEach((quote, index) => {
      if (words.length === quotes.length) {
        quote.textContent = words[index].replace(/^> ?/gm, "");
      }
      const place = parts.indexOf(quote), label = parts[place - 1];
      const reference = references[index];
      if (reference && label) {
        label.className = "chat-answer-place";
        this.link(label, [...label.childNodes], reference);
        const day = document.createElement("span");
        day.className = "chat-answer-day";
        day.textContent = this.page.day(reference.timestamp);
        label.append(day);
      }
      // KíLín's answer stands between this quote and the next place, or the
      // end.
      const next = index + 1 < quotes.length
        ? parts.indexOf(quotes[index + 1]) - 1 : end;
      parts.slice(place, next).forEach((part) => {
        // What stands above a list in an answer is no title of this one.
        part.classList.remove("chat-answer-heading");
        if (part !== quote) part.classList.add("chat-answer-said");
      });
    });
  }

  /**
   * Link the items of a list, with what came out of a question below it.
   *
   * @param body Rendered answer.
   * @param items Items of its lists.
   * @param references One reference for each item. Something to remember has
   *   no number to go to if its chat is no longer there.
   */
  lines(body, items, references) {
    // The name of a chat, or another heading, above its list.
    [...body.children].forEach((part, index, all) => {
      if (index && all[index + 1]?.nodeName === "UL") {
        part.classList.add("chat-answer-heading");
      }
    });
    items.forEach((line, index) => {
      const reference = references[index];
      // The further questions of a topic stand in a list below its first one,
      // outside of its link.
      const further = [...line.childNodes].filter((part) => part.nodeName === "UL");
      // The renderer puts an empty text before an emphasis.
      const parts = [...line.childNodes].filter(
        (part) => part.nodeName !== "#text" || part.textContent);
      // The user's own words have no outcome.
      const own = reference?.remembered || reference?.told;
      const place = own ? -1 : parts.findIndex((part) =>
        part.nodeName === "#text" && part.textContent.includes(ANSWER_ARROW));
      if (place >= 0) {
        const [question, ...outcome] = parts[place].textContent.split(ANSWER_ARROW);
        const below = document.createElement("span");
        below.className = "chat-answer-outcome";
        below.append(outcome.join(ANSWER_ARROW), ...parts.slice(place + 1));
        parts.splice(place, parts.length, ...(question ? [question] : []), below);
      }
      if (reference?.number) this.link(line, parts, reference);
      else line.replaceChildren(...parts);
      line.append(...further);
    });
  }
}

globalThis.ChatAnswers = ChatAnswers;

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
    body.classList.add("chat-answer");
    if (about.kind === "topic") {
      // What KíLín always remembers about the topic stands above the quotes.
      this.lines(body, references.filter((item) => item.remembered), about.kind);
      this.quotes(body, references.filter((item) => !item.remembered), turn.answer);
    } else this.lines(body, references, about.kind);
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
   * as they were written, not what Markdown makes of them.
   *
   * @param body Rendered answer.
   * @param references One reference for each quote.
   * @param text Saved answer.
   */
  quotes(body, references, text) {
    const words = text.split("\n\n").filter((part) => part.startsWith(">"));
    const parts = [...body.children];
    const quotes = parts.filter((part) => part.nodeName === "BLOCKQUOTE");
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
      // KíLín's sentence stands between this quote and the next place, or
      // the last line of the answer.
      const next = index + 1 < quotes.length
        ? parts.indexOf(quotes[index + 1]) - 1 : parts.length - 1;
      parts.slice(place + 1, next).forEach(
        (part) => part.classList.add("chat-answer-said"));
    });
  }

  /**
   * Link the items of a list, with what came out of a question below it.
   *
   * @param body Rendered answer.
   * @param references One reference for each item. Something to remember has
   *   none to go to if its chat is no longer there.
   * @param kind Kind of the question; a summary has further questions below
   *   the first one of each topic.
   */
  lines(body, references, kind) {
    // The name of a chat, or another heading, above its list.
    [...body.children].forEach((part, index, all) => {
      if (index && all[index + 1]?.nodeName === "UL") {
        part.classList.add("chat-answer-heading");
      }
    });
    [...body.querySelectorAll("li")].forEach((line, index) => {
      const reference = references[index];
      // The renderer puts an empty text before an emphasis.
      const parts = [...line.childNodes].filter(
        (part) => part.nodeName !== "#text" || part.textContent);
      if (reference?.remembered) {
        // The user's own words have no outcome.
        if (reference.number) this.link(line, parts, reference);
        return;
      }
      if (kind === "summary" && parts[0]?.nodeName !== "STRONG") {
        line.classList.add("chat-answer-further");
      }
      const place = parts.findIndex((part) =>
        part.nodeName === "#text" && part.textContent.includes(ANSWER_ARROW));
      if (place >= 0) {
        const [question, ...outcome] = parts[place].textContent.split(ANSWER_ARROW);
        const below = document.createElement("span");
        below.className = "chat-answer-outcome";
        below.append(outcome.join(ANSWER_ARROW), ...parts.slice(place + 1));
        parts.splice(place, parts.length, ...(question ? [question] : []), below);
      }
      if (reference) this.link(line, parts, reference);
    });
  }
}

globalThis.ChatAnswers = ChatAnswers;

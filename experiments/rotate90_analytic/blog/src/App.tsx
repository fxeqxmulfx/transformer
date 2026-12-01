import { useEffect, useRef, useSyncExternalStore } from "react";
import { featured, findArticle, topics } from "./articles.ts";
import type { Article, Topic } from "./articles.ts";
import { articlesFor, routeToHash } from "./core.ts";
import type { Filter, Message, State } from "./core.ts";
import { DivisionTable } from "./DivisionTable.tsx";
import { ResidualFigure } from "./Figure.tsx";
import { MaskGrid } from "./MaskGrid.tsx";
import type { Store } from "./store.ts";

type Send = (message: Message) => void;

const dateFormat = new Intl.DateTimeFormat("en", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});

function Wordmark() {
  return (
    <>
      <span className="mark" aria-hidden="true"><i /><i /><i /></span>
      <span>Field Notes</span>
    </>
  );
}

function Bookmark({ article, saved, send }: { article: Article; saved: boolean; send: Send }) {
  return (
    <button
      className="bookmark"
      type="button"
      aria-label={"Bookmark " + article.title}
      aria-pressed={saved}
      onClick={() => send({ type: "toggle-bookmark", id: article.id })}
    >
      <span className="bookmark-icon" aria-hidden="true" />
    </button>
  );
}

function Byline({ article }: { article: Article }) {
  return (
    <p className="byline">
      <time dateTime={article.date}>{dateFormat.format(new Date(article.date))}</time>
      <span aria-hidden="true">·</span>
      <span>{article.minutes} min read</span>
    </p>
  );
}

function ArticleCard({ article, saved, send }: { article: Article; saved: boolean; send: Send }) {
  return (
    <article className="note-card">
      <div className="note-card-top">
        <span className="topic">{topics[article.topic]}</span>
        <Bookmark article={article} saved={saved} send={send} />
      </div>
      <h3>
        <button type="button" className="note-title" onClick={() => send({ type: "open-article", id: article.id })}>
          {article.title}
        </button>
      </h3>
      <p className="note-lead">{article.lead}</p>
      <Byline article={article} />
    </article>
  );
}

const filters: readonly Filter[] = ["all", ...(Object.keys(topics) as Topic[])];

function Journal({ state, send }: { state: State; send: Send }) {
  if (state.route.page !== "journal") return null;
  const filter = state.route.filter;
  const notes = articlesFor(state.route, state.saved).filter((note) => filter !== "all" || note.id !== featured.id);
  return (
    <>
      <section className="intro">
        <h1>How models learn</h1>
        <p>A research journal on model behavior and the tools used to study it.</p>
      </section>
      {filter === "all" && (
        <section className="feature" aria-label="Featured note">
          <div className="feature-copy">
            <span className="topic">{topics[featured.topic]}</span>
            <h2>{featured.title}</h2>
            <p className="feature-lead">{featured.lead}</p>
            <Byline article={featured} />
            <button
              type="button"
              className="primary"
              onClick={() => send({ type: "open-article", id: featured.id })}
            >
              Read the study
            </button>
          </div>
          <ResidualFigure demo={state.demo} send={send} />
        </section>
      )}
      <section className="archive" aria-labelledby="notes-heading">
        <div className="archive-head">
          <h2 id="notes-heading">Notes</h2>
          <div className="filters" role="group" aria-label="Filter notes">
            {filters.map((option) => (
              <button
                key={option}
                type="button"
                aria-pressed={filter === option}
                onClick={() => send({ type: "show-journal", filter: option })}
              >
                {option === "all" ? "All notes" : topics[option]}
              </button>
            ))}
          </div>
        </div>
        <div className="note-grid">
          {notes.map((article) => (
            <ArticleCard key={article.id} article={article} saved={state.saved.includes(article.id)} send={send} />
          ))}
        </div>
      </section>
    </>
  );
}

function ReaderTable({ table }: { table: NonNullable<Article["sections"][number]["table"]> }) {
  return (
    <div className="table-scroll" role="region" aria-label={table.caption} tabIndex={0}>
      <table className="article-table">
        <caption>{table.caption}</caption>
        <thead>
          <tr>{table.headings.map((heading) => <th scope="col" key={heading}>{heading}</th>)}</tr>
        </thead>
        <tbody>
          {table.rows.map(([label, ...values], index) => (
            <tr key={index}>
              <th scope="row">{label}</th>
              {values.map((value, column) => <td key={column}>{value}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Reader({ article, state, send }: { article: Article; state: State; send: Send }) {
  return (
    <article className="reader">
      <header className="reader-head">
        <button type="button" className="return-link" onClick={() => send({ type: "show-journal", filter: article.topic })}>
          {topics[article.topic]}
        </button>
        <h1>{article.title}</h1>
        <p className="reader-lead">{article.lead}</p>
        <div className="reader-meta">
          <Byline article={article} />
          <Bookmark article={article} saved={state.saved.includes(article.id)} send={send} />
        </div>
      </header>
      {article.sections.map((section) => {
        const related = section.relatedArticle && findArticle(section.relatedArticle);
        return (
          <section className="reader-section" key={section.title}>
            <h2>{section.title}</h2>
            {section.paragraphs.map((paragraph) => <p key={paragraph}>{paragraph}</p>)}
            {related && (
              <p className="article-source">
                <a href={routeToHash({ page: "article", id: related.id })}>{related.title}</a>
              </p>
            )}
            {section.table && <ReaderTable table={section.table} />}
            {section.source && <p className="article-source"><a href={section.source.href}>{section.source.label}</a></p>}
            {section.figure && <ResidualFigure demo={state.demo} send={send} />}
            {section.maskGrid && <MaskGrid />}
            {section.divisionTable && <DivisionTable />}
          </section>
        );
      })}
    </article>
  );
}

function Saved({ state, send }: { state: State; send: Send }) {
  const notes = articlesFor(state.route, state.saved);
  return (
    <section className="saved-page">
      <h1>Saved notes</h1>
      {notes.length ? (
        <div className="note-grid">
          {notes.map((article) => <ArticleCard key={article.id} article={article} saved send={send} />)}
        </div>
      ) : (
        <div className="empty">
          <p>Bookmark a note to keep it here.</p>
          <button className="primary" type="button" onClick={() => send({ type: "show-journal" })}>
            Browse the journal
          </button>
        </div>
      )}
    </section>
  );
}

export function App({ store }: { store: Store }) {
  const state = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const { send } = store;
  const article = state.route.page === "article" ? findArticle(state.route.id) : undefined;
  const page = state.route.page;
  const articleId = article?.id;
  const main = useRef<HTMLElement>(null);
  const previousPage = useRef({ page, articleId });

  useEffect(() => {
    if (previousPage.current.page !== page || previousPage.current.articleId !== articleId) {
      main.current?.focus({ preventScroll: true });
      previousPage.current = { page, articleId };
    }
  }, [page, articleId]);

  return (
    <>
      <header className="site-header">
        <div className="site-shell masthead">
          <button className="wordmark" type="button" onClick={() => send({ type: "show-journal" })}>
            <Wordmark />
          </button>
          <nav className="site-nav" aria-label="Main">
            <button
              type="button"
              aria-current={page === "journal" ? "page" : undefined}
              onClick={() => send({ type: "show-journal" })}
            >
              Journal
            </button>
            <button
              type="button"
              aria-current={page === "saved" ? "page" : undefined}
              onClick={() => send({ type: "show-saved" })}
            >
              Saved
              {state.saved.length > 0 && <span className="saved-count">{state.saved.length}</span>}
            </button>
          </nav>
        </div>
      </header>
      <main className="site-shell main-content" ref={main} tabIndex={-1}>
        {page === "journal" && <Journal state={state} send={send} />}
        {article && <Reader article={article} state={state} send={send} />}
        {page === "saved" && <Saved state={state} send={send} />}
      </main>
      <footer className="site-footer">
        <div className="site-shell footer-line">
          <button type="button" className="wordmark" onClick={() => send({ type: "show-journal" })}>
            <Wordmark />
          </button>
          <button type="button" onClick={() => send({ type: "open-article", id: "an-event-driven-blog" })}>
            How this site works
          </button>
        </div>
      </footer>
    </>
  );
}

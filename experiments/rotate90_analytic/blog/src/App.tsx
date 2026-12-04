import { useEffect, useRef } from "react";
import { useStore } from "zustand";
import { findArticle, topics } from "./articles.ts";
import type { Article, Topic } from "./articles.ts";
import { articlesFor, routeToHash } from "./core.ts";
import type { Filter, Send } from "./core.ts";
import { AttentionNormEffects } from "./AttentionNormEffects.tsx";
import { CapriMilliDivisionGraph, CapriMilliGraph } from "./CapriMilliGraph.tsx";
import { DivisionProof } from "./DivisionProof.tsx";
import { DivisionTable, DivisionTrace } from "./DivisionTable.tsx";
import { MaskGrid } from "./MaskGrid.tsx";
import { ResidualComparison } from "./ResidualScale.tsx";
import type { Store } from "./store.ts";

function Wordmark() {
  return (
    <>
      <span className="mark" aria-hidden="true"><i /><i /><i /></span>
      <span>Field Notes</span>
    </>
  );
}

function Byline({ article }: { article: Article }) {
  const formatUtc = (timestamp: string) => timestamp.replace("T", " ").replace("Z", " UTC");

  return (
    <p className="byline">
      <span>Created <time dateTime={article.createdAt}>{formatUtc(article.createdAt)}</time></span>
      <span>Updated <time dateTime={article.updatedAt}>{formatUtc(article.updatedAt)}</time></span>
      <span>{article.minutes} min read</span>
    </p>
  );
}

const journalFilters = ["all", ...(Object.keys(topics) as Topic[])] as const;

function Journal({ filter, send }: { filter: Filter; send: Send }) {
  const notes = articlesFor(filter);
  return (
    <section className="journal" aria-labelledby="notes-heading">
      <header className="journal-head">
        <h1 id="notes-heading">Notes</h1>
        <div className="journal-filters" role="group" aria-label="Filter by topic">
          {journalFilters.map((option) => (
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
      </header>
      <ul className="journal-list" role="list">
        {notes.map((article) => (
          <li className="journal-row" key={article.id}>
            <a className="journal-entry" href={routeToHash({ page: "article", id: article.id })}>
              <span className="journal-title">{article.title}</span>
              <span className="journal-preview">{article.lead}</span>
            </a>
            <a
              className="journal-tag"
              href={routeToHash({ page: "journal", filter: article.topic })}
              aria-current={filter === article.topic ? "page" : undefined}
            >
              {topics[article.topic]}
            </a>
          </li>
        ))}
      </ul>
    </section>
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

function Reader({ article, store }: { article: Article; store: Store }) {
  const { send } = store;
  return (
    <article className="reader">
      <header className="reader-head">
        <button type="button" className="return-link" onClick={() => send({ type: "show-journal", filter: article.topic })}>
          {topics[article.topic]}
        </button>
        <h1>{article.title}</h1>
        <p className="reader-lead">{article.lead}</p>
        <Byline article={article} />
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
            {section.maskGrid && <MaskGrid store={store} />}
            {section.capriMilliGraph === "division" && <CapriMilliDivisionGraph store={store} />}
            {section.capriMilliGraph === true && <CapriMilliGraph store={store} />}
            {section.attentionNormEffects && <AttentionNormEffects store={store} />}
            {section.divisionTable && <DivisionTable store={store} />}
            {section.divisionProof && <DivisionProof store={store} />}
            {section.divisionTrace && <DivisionTrace store={store} />}
            {section.residualComparison && <ResidualComparison kind={section.residualComparison} store={store} />}
            {section.closingParagraphs?.map((paragraph) => <p key={paragraph}>{paragraph}</p>)}
            {section.sources?.map(({ label, href }) => (
              <p className="article-source" key={href}><a href={href}>{label}</a></p>
            ))}
          </section>
        );
      })}
    </article>
  );
}

export function App({ store }: { store: Store }) {
  const route = useStore(store, (state) => state.route);
  const { send } = store;
  const article = route.page === "article" ? findArticle(route.id) : undefined;
  const page = route.page;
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
          </nav>
        </div>
      </header>
      <main className="site-shell main-content" ref={main} tabIndex={-1}>
        {route.page === "journal" && <Journal filter={route.filter} send={send} />}
        {article && <Reader article={article} store={store} />}
      </main>
      <footer className="site-footer">
        <div className="site-shell footer-line">
          <button type="button" className="wordmark" onClick={() => send({ type: "show-journal" })}>
            <Wordmark />
          </button>
          <div className="footer-links">
            <a href="https://github.com/fxeqxmulfx">Mikhail Borisov</a>
            <a href="https://github.com/fxeqxmulfx/transformer">GitHub repository</a>
          </div>
        </div>
      </footer>
    </>
  );
}

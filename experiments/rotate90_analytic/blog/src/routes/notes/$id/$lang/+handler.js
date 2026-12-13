import { findArticle } from "../../../../articles.ts";
import { isLang } from "../../../../i18n.ts";

/** A translation: English lives one level up, at the note's own path. */
export const GET = ({ params }, next) =>
  params.lang !== "en" && isLang(params.lang) && findArticle(params.id, params.lang) ? next() : null;

import { findArticle } from "../../../articles.ts";

export const GET = ({ params }, next) => findArticle(params.id) ? next() : null;

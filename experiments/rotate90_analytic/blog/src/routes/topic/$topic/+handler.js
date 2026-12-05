import { topics } from "../../../articles.ts";

export const GET = ({ params }, next) => Object.hasOwn(topics, params.topic) ? next() : null;

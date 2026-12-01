import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
import { startBrowser } from "./browser.ts";
import "./styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("The application root is missing");
createRoot(root).render(<App store={startBrowser(window)} />);

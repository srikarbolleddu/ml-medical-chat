import { ChatDemo, ExplorePanel } from "@srikarbolleddu/ml-demo-kit";
import { client, isLive } from "./client";

const CASE_STUDY = "https://srikarbolleddu.com/projects/ai-powered-chat-application";
const REPO = "https://github.com/srikarbolleddu/ml-medical-chat";
const MEDLINEPLUS = "https://medlineplus.gov/";

export function App() {
  return (
    <div className="page">
      <nav className="topbar" aria-label="Site">
        <a href={CASE_STUDY}>← Back to the case study</a>
        <a href={REPO} target="_blank" rel="noopener noreferrer">
          View code <span aria-hidden="true">↗</span>
          <span className="visually-hidden"> (opens in a new tab)</span>
        </a>
      </nav>

      <header className="intro">
        <p className="eyebrow">Live demo · Retrieval-augmented generation</p>
        <h1>Ask a health question, get a cited answer</h1>
        <p>
          The assistant searches about a thousand MedlinePlus health topics for
          the passages that answer your question, then has a language model
          answer only from those passages and number its sources. If nothing
          relevant is found, it says so instead of guessing.
        </p>
      </header>

      {!isLive && (
        <p className="notice" role="note">
          Showing responses recorded from the service. The live assistant isn't
          connected yet, so only the suggested questions work.
        </p>
      )}

      <section aria-labelledby="try" className="section">
        <h2 id="try">Try it</h2>
        <ChatDemo client={client} hideHeader />
      </section>

      <section aria-labelledby="explore" className="section">
        <h2 id="explore">How well does it find the right passage?</h2>
        <ExplorePanel client={client} />
      </section>

      <footer className="footer">
        <p>
          Project from the UT Austin Post-Graduate Program in AI &amp; Machine
          Learning, rebuilt from scratch on public-domain health information.
        </p>
        <p>
          Content:{" "}
          <a href={MEDLINEPLUS} target="_blank" rel="noopener noreferrer">
            MedlinePlus.gov
          </a>{" "}
          health topic summaries, U.S. National Library of Medicine (public
          domain). Questions are sent to the language model once and never
          stored.
        </p>
      </footer>
    </div>
  );
}

import {
  createHttpClient,
  createMockClient,
  DemoApiError,
  type ChatReply,
  type ChatRequest,
  type DemoClient,
  type DemoSample,
  type DemoSchema,
  type ExploreData,
} from "@srikarbolleddu/ml-demo-kit";
import fixture from "./fixture.json";

const samples = fixture.samples as DemoSample[];
const replies = fixture.replies as ChatReply[];

/** The recorded reply for a suggested question; anything else needs the live service. */
function recordedReply(req: ChatRequest): ChatReply {
  const index = samples.findIndex((s) => s.inputs.question === req.question);
  if (index < 0) {
    throw new DemoApiError(
      "server",
      "Typed questions need the live assistant, which isn't connected yet. Try a suggested question.",
    );
  }
  return replies[index]!;
}

const apiUrl = import.meta.env.VITE_DEMO_API_URL as string | undefined;

/** The live API when configured at build time; otherwise responses recorded from it. */
export const isLive = Boolean(apiUrl);

export const client: DemoClient = apiUrl
  ? createHttpClient(apiUrl, { timeoutMs: 30_000 })
  : createMockClient(
      {
        schema: fixture.schema as DemoSchema,
        samples,
        explore: fixture.explore as ExploreData,
        chat: recordedReply,
      },
      400,
    );

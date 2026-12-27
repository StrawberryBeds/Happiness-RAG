import 'dotenv/config';
import { readFileSync } from 'node:fs';
// import { PDFLoader } from '@langchain/document_loaders/fs/pdf';
import { Document } from '@langchain/core/documents';
import { PDFParse } from 'pdf-parse';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory';
import { createRetrieverTool } from '@langchain/classic/tools/retriever';
import { MistralAIEmbeddings, ChatMistralAI } from '@langchain/mistralai';
import { createAgent } from 'langchain';
import { MemorySaver } from '@langchain/langgraph';

const corpusPaths = [
  './corpus/colour_of_race.pdf',
  './corpus/convenience_store_woman_review.pdf',
  './corpus/fear_of_happiness.pdf',
  './corpus/happiness_index.pdf',
  './corpus/sonnet_10_i_have_sought_happiness.pdf',
  './corpus/the_trickle-down_theory_of_happiness.pdf',
  './corpus/the_work_of_happiness.pdf',
];

async function loadCorpusDocs(
  docPaths: string[] = corpusPaths
): Promise<Document[]> {
  const documents: Document[] = [];
  for (const path of docPaths) {
    const parser = new PDFParse({
      data: new Uint8Array(readFileSync(path)),
    });
    try {
      const { pages } = await parser.getText();
      documents.push(
        ...pages.map(
          (page) =>
            new Document({
              pageContent: page.text,
              metadata: { source: path, page: page.num - 1 },
            })
        )
      );
    } finally {
      await parser.destroy();
    }
  }
  return documents;
}

// 2. Split, embed with Mistral, index in memory.
const docs = await loadCorpusDocs();
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
const chunks = await splitter.splitDocuments(docs);

const embeddings = new MistralAIEmbeddings({ model: 'mistral-embed' });
const vectorStore = new MemoryVectorStore(embeddings);
await vectorStore.addDocuments(chunks);

// 3. Retriever tool: the PDF replaces the course's SQL database.
const retriever = vectorStore.asRetriever({ k: 4 });
const retrievePdf = createRetrieverTool(retriever, {
  name: 'retrieve_happiness_corpus',
  description:
    "Search and return passages from the Happiness corpus. Use this for any question about the document's content.",
});

// 4. Mistral chat model.
// Small 4 with reasoning disabled avoids the thinking-block replay bug in
// @langchain/mistralai 1.2.2 (langchain-ai/langchainjs issue #11751).
class ChatMistralNoReasoning extends ChatMistralAI {
  invocationParams(options?: this['ParsedCallOptions']) {
    return {
      ...super.invocationParams(options),
      reasoningEffort: 'none' as const,
    };
  }
}

const llm = new ChatMistralNoReasoning({
  model: 'mistral-small-2603',
  temperature: 0,
});

// 5. Agent: same wiring as the course's sql_agent2.ts (default export + checkpointer = Studio works).
const agent = createAgent({
  model: llm,
  tools: [retrievePdf],
  systemPrompt: `You are a careful guide to a single PDF document.
Rules:
- Call retrieve_happiness_corpus before answering any question about the documents.
- Base every answer only on the returned passages. If the document does not contain the answer, say so.
- After each claim, cite the page number from the passage metadata.`,
  checkpointer: new MemorySaver(),
});

export default agent;

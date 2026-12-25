import 'dotenv/config';
import { readFileSync } from 'node:fs';
import { Document } from '@langchain/core/documents';
import { PDFParse } from 'pdf-parse';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory';
import { createRetrieverTool } from '@langchain/classic/tools/retriever';
import { MistralAIEmbeddings, ChatMistralAI } from '@langchain/mistralai';
import { createAgent } from 'langchain';
import { MemorySaver } from '@langchain/langgraph';

// 1. Load the PDF: one page -> one Document, metadata kept for citations.
//    (Current tutorial API; older examples use PDFLoader from @langchain/community. Don't mix the two.)
async function loadPdfPages(filePath: string): Promise<Document[]> {
  const parser = new PDFParse({ data: new Uint8Array(readFileSync(filePath)) });
  try {
    const { pages } = await parser.getText();
    return pages.map(
      (page) =>
        new Document({
          pageContent: page.text,
          metadata: { source: filePath, page: page.num - 1 },
        })
    );
  } finally {
    await parser.destroy();
  }
}

// 2. Split, embed with Mistral, index in memory.
const docs = await loadPdfPages('./corpus/happiness.pdf');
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
  name: 'retrieve_happiness_pdf',
  description:
    "Search and return passages from the Happiness PDF. Use this for any question about the document's content.",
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
- Call retrieve_happiness_pdf before answering any question about the document.
- Base every answer only on the returned passages. If the document does not contain the answer, say so.
- After each claim, cite the page number from the passage metadata.`,
  checkpointer: new MemorySaver(),
});

export default agent;

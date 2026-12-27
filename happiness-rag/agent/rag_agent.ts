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

const corpusJSON = './corpus/library_metadata_phases_0-2.json';

const corpusPDFs = [
  './corpus/colour_of_race.pdf',
  './corpus/convenience_store_woman_review.pdf',
  './corpus/fear_of_happiness.pdf',
  './corpus/happiness_index.pdf',
  './corpus/sonnet_10_i_have_sought_happiness.pdf',
  './corpus/the_trickle-down_theory_of_happiness.pdf',
  './corpus/the_work_of_happiness.pdf',
  './corpus/happy_lyrics.pdf',
  './corpus/catechism_of_the_catholic _church_3_1_2_-_our_vocation_to_beatitude_-_III_christian_beatitude.pdf',
  './corpus/catechism_of_the_Catholic_Church_3_1_2 - our_vocation_to_beatitude-_the_desire_for_happiness.pdf',
  './corpus/catechism_of_the_catholic_church_3_1_2_-_our_vocation_to_beatitude_in_brief.pdf',
  './corpus/catechism_of_the-catholic_church_3_1_1_-_our_vocation_to_beatitude_I_the_beatitudes.pdf',
  './corpus/happiness.pdf',
  './corpus/pope_at_Angelus_Beatitudes_can_become_a_measure_of_happiness_vatican_news.pdf',
  './corpus/things_to_come_review_–_isabelle_huppert_in_exquisite_agony.pdf',
];

async function loadCorpusDocs(
  docPaths: string[] = corpusPDFs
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

function loadCorpusMetadata(jsonPath: string = corpusJSON): Document[] {
  const records: unknown = JSON.parse(readFileSync(jsonPath, 'utf8'));
  if (!Array.isArray(records)) {
    throw new TypeError(`Expected an array of metadata records in ${jsonPath}`);
  }

  return records.map((record: unknown, index: number) => {
    if (
      typeof record !== 'object' ||
      record === null ||
      Array.isArray(record)
    ) {
      throw new TypeError(
        `Expected metadata record ${index + 1} in ${jsonPath} to be an object`
      );
    }

    const fields = Object.entries(record as Record<string, unknown>);
    const title = fields.find(([key]) => key === 'title')?.[1];
    return new Document({
      pageContent: fields
        .map(
          ([key, value]) =>
            `${key}: ${typeof value === 'string' ? value : (JSON.stringify(value) ?? 'null')}`
        )
        .join('\n'),
      metadata: {
        source: jsonPath,
        record: index + 1,
        ...(typeof title === 'string' ? { title } : {}),
      },
    });
  });
}

// 2. Split, embed with Mistral, index in memory.
const docs = [...(await loadCorpusDocs()), ...loadCorpusMetadata()];
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
const chunks = await splitter.splitDocuments(docs);

const embeddings = new MistralAIEmbeddings({ model: 'mistral-embed' });
const vectorStore = new MemoryVectorStore(embeddings);
await vectorStore.addDocuments(chunks);

// 3. Retriever tool for the PDF and metadata documents.
const retriever = vectorStore.asRetriever({ k: 4 });
const retrieveCorpus = createRetrieverTool(retriever, {
  name: 'retrieve_happiness_corpus',
  description:
    'Search the Happiness PDFs and their library metadata for relevant passages.',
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
  tools: [retrieveCorpus],
  systemPrompt: `You are a careful guide to a corpus of documents about Happiness.
Rules:
- Call retrieve_happiness_corpus before answering any question about the documents.
- Base every answer only on the returned passages. If the document does not contain the answer, say so.
- Cite the PDF source and page when available; cite JSON metadata by title or file name.`,
  checkpointer: new MemorySaver(),
});

export default agent;

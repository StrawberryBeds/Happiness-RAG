import 'dotenv/config';
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { createHash } from 'node:crypto';
import { z } from 'zod';
import { Document } from '@langchain/core/documents';
import { tool } from '@langchain/core/tools';
import { PDFParse } from 'pdf-parse';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { PGVectorStore } from '@langchain/pgvector';
import type { DistanceStrategy } from '@langchain/pgvector';
// import { createRetrieverTool } from '@langchain/classic/tools/retriever';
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

// 1. Load the manifest as a lookup table keyed by normalized filename
type ManifestRecord = Record<string, unknown>;

function loadManifestLookup(jsonPath: string): Map<string, ManifestRecord> {
  const records: unknown = JSON.parse(readFileSync(jsonPath, 'utf8'));
  if (!Array.isArray(records)) {
    throw new TypeError(`Expected an array of metadata records in ${jsonPath}`);
  }

  const lookup = new Map<string, ManifestRecord>();

  records.forEach((record: unknown, index: number) => {
    if (
      typeof record !== 'object' ||
      record === null ||
      Array.isArray(record)
    ) {
      throw new TypeError(
        `Expected metadata record ${index + 1} to be an object`
      );
    }
    const rec = record as ManifestRecord;

    // Adjust this list if your JSON uses a different key for the PDF filename/path
    const rawFile =
      (rec.file_name as string) ??
      (rec.filename as string) ??
      (rec.file as string) ??
      (rec.path as string) ??
      (rec.source as string);

    if (typeof rawFile === 'string') {
      lookup.set(basename(rawFile).trim().toLowerCase(), rec);
    }
  });

  return lookup;
}

// 2. Load PDFs, attach matching manifest metadata + SHA-256 to every chunk
async function buildVerifiedChunks(
  docPaths: string[] = corpusPDFs,
  jsonPath: string = corpusJSON
): Promise<{ chunks: Document[]; ids: string[] }> {
  const manifestLookup = loadManifestLookup(jsonPath);
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  const allChunks: Document[] = [];
  const allIds: string[] = [];

  // Sort paths for 100% deterministic ingestion order
  for (const path of [...docPaths].sort()) {
    const fileBytes = readFileSync(path);
    const sha256 = createHash('sha256').update(fileBytes).digest('hex');
    const fileName = basename(path);
    const manifestMeta =
      manifestLookup.get(fileName.trim().toLowerCase()) ?? {};

    const parser = new PDFParse({ data: new Uint8Array(fileBytes) });
    try {
      const { pages } = await parser.getText();

      for (const page of pages) {
        const pageNum = page.num; // 1-based page number
        const pageDoc = new Document({
          pageContent: page.text,
          metadata: {},
        });

        const pageChunks = await splitter.splitDocuments([pageDoc]);

        pageChunks.forEach((chunk, chunkIndex) => {
          chunk.metadata = {
            ...manifestMeta, // Merges title, author, phase, etc. directly onto the chunk
            manifest_source: jsonPath,
            source: path,
            file_name: fileName,
            sha256: sha256.slice(0, 12),
            page: pageNum,
            chunk_index: chunkIndex,
          };

          // Deterministic ID prevents duplicates in pgvector on restart
          const key = `${fileName}::p${pageNum}::c${chunkIndex}::${sha256}`;
          const h = createHash('sha256').update(key).digest('hex');
          const deterministicId = `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20, 32)}`;
          allChunks.push(chunk);
          allIds.push(deterministicId);
        });
      }
    } finally {
      await parser.destroy();
    }
  }

  return { chunks: allChunks, ids: allIds };
}

// 3. Connect to pgvector and upsert deterministically
const embeddings = new MistralAIEmbeddings({ model: 'mistral-embed' });

const vectorStore = await PGVectorStore.initialize(embeddings, {
  postgresConnectionOptions: {
    connectionString: process.env.DATABASE_URL,
  },
  tableName: 'happiness_corpus',
  columns: {
    idColumnName: 'id',
    vectorColumnName: 'embedding',
    contentColumnName: 'content',
    metadataColumnName: 'metadata',
  },
  distanceStrategy: 'cosine' as DistanceStrategy,
});

const { chunks, ids } = await buildVerifiedChunks();
// await vectorStore.addDocuments(chunks, { ids });
const { rows } = await vectorStore.pool.query(
  'SELECT id::text FROM happiness_corpus WHERE id = ANY($1::uuid[])',
  [ids]
);
const existing = new Set(rows.map((r) => r.id));
const fresh = ids.flatMap((id, i) => (existing.has(id) ? [] : [i]));

if (fresh.length > 0) {
  await vectorStore.addDocuments(
    fresh.map((i) => chunks[i]),
    { ids: fresh.map((i) => ids[i]) }
  );
}

// 4. Custom retriever tool that exposes full manifest metadata + deterministic sorting
const retrieveCorpus = tool(
  async ({ query }) => {
    const rawDocs = await vectorStore.similaritySearch(query, 4);

    // Deterministic sort prevents context-order drift
    const sortedDocs = rawDocs.sort(
      (a, b) =>
        String(a.metadata.file_name).localeCompare(
          String(b.metadata.file_name)
        ) ||
        Number(a.metadata.page) - Number(b.metadata.page) ||
        Number(a.metadata.chunk_index) - Number(b.metadata.chunk_index)
    );

    return sortedDocs
      .map((doc) => {
        const {
          source,
          file_name,
          page,
          chunk_index,
          sha256,
          ...manifestFields
        } = doc.metadata;

        const manifestSummary = Object.entries(manifestFields)
          .map(
            ([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`
          )
          .join(' | ');

        return [
          `[SOURCE | file=${file_name} | path=${source} | page=${page} | chunk=${chunk_index} | sha256=${sha256}${manifestSummary ? ` | ${manifestSummary}` : ''}]`,
          doc.pageContent,
        ].join('\n');
      })
      .join('\n\n---\n\n');
  },
  {
    name: 'retrieve_happiness_corpus',
    description:
      'Search the Happiness PDFs and return passages with their verified library manifest metadata.',
    schema: z.object({
      query: z.string().describe('The search query to find relevant passages.'),
    }),
  }
);

// 5. Mistral chat model (preserving your reasoningEffort fix for @langchain/mistralai 1.2.2)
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

// 6. Agent with strict verification instructions
const agent = createAgent({
  model: llm,
  tools: [retrieveCorpus],
  systemPrompt: `You are a careful guide to a corpus of documents about Happiness.
Rules:
- Call retrieve_happiness_corpus before answering any question about the documents.
- Base every answer only on the returned passages. If the documents do not contain the answer, say so.
- Every passage begins with a [SOURCE | ...] header containing its verified manifest metadata (file, path, page, sha256, and library fields).
- At the end of your response, include a "Verified Sources" section listing the exact manifest metadata (Title, File/Path, Page, SHA-256, and any relevant manifest fields) from the [SOURCE] headers you used so the user can verify them.`,
  checkpointer: new MemorySaver(),
});

export default agent;

// async function loadCorpusDocs(
//   docPaths: string[] = corpusPDFs
// ): Promise<Document[]> {
//   const documents: Document[] = [];
//   for (const path of docPaths) {
//     const parser = new PDFParse({
//       data: new Uint8Array(readFileSync(path)),
//     });
//     try {
//       const { pages } = await parser.getText();
//       documents.push(
//         ...pages.map(
//           (page) =>
//             new Document({
//               pageContent: page.text,
//               metadata: { source: path, page: page.num - 1 },
//             })
//         )
//       );
//     } finally {
//       await parser.destroy();
//     }
//   }
//   return documents;
// }

// function loadCorpusMetadata(jsonPath: string = corpusJSON): Document[] {
//   const records: unknown = JSON.parse(readFileSync(jsonPath, 'utf8'));
//   if (!Array.isArray(records)) {
//     throw new TypeError(`Expected an array of metadata records in ${jsonPath}`);
//   }

//   return records.map((record: unknown, index: number) => {
//     if (
//       typeof record !== 'object' ||
//       record === null ||
//       Array.isArray(record)
//     ) {
//       throw new TypeError(
//         `Expected metadata record ${index + 1} in ${jsonPath} to be an object`
//       );
//     }

//     const fields = Object.entries(record as Record<string, unknown>);
//     const title = fields.find(([key]) => key === 'title')?.[1];
//     return new Document({
//       pageContent: fields
//         .map(
//           ([key, value]) =>
//             `${key}: ${typeof value === 'string' ? value : (JSON.stringify(value) ?? 'null')}`
//         )
//         .join('\n'),
//       metadata: {
//         source: jsonPath,
//         record: index + 1,
//         ...(typeof title === 'string' ? { title } : {}),
//       },
//     });
//   });
// }

// // 2. Split, embed with Mistral, index in memory.
// const docs = [...(await loadCorpusDocs()), ...loadCorpusMetadata()];
// const splitter = new RecursiveCharacterTextSplitter({
//   chunkSize: 1000,
//   chunkOverlap: 200,
// });
// const chunks = await splitter.splitDocuments(docs);

// const embeddings = new MistralAIEmbeddings({ model: 'mistral-embed' });
// const vectorStore = new MemoryVectorStore(embeddings);
// await vectorStore.addDocuments(chunks);

// // 3. Retriever tool for the PDF and metadata documents.
// const retriever = vectorStore.asRetriever({ k: 4 });
// const retrieveCorpus = createRetrieverTool(retriever, {
//   name: 'retrieve_happiness_corpus',
//   description:
//     'Search the Happiness PDFs and their library metadata for relevant passages.',
// });

// // 4. Mistral chat model.
// // Small 4 with reasoning disabled avoids the thinking-block replay bug in
// // @langchain/mistralai 1.2.2 (langchain-ai/langchainjs issue #11751).
// class ChatMistralNoReasoning extends ChatMistralAI {
//   invocationParams(options?: this['ParsedCallOptions']) {
//     return {
//       ...super.invocationParams(options),
//       reasoningEffort: 'none' as const,
//     };
//   }
// }

// const llm = new ChatMistralNoReasoning({
//   model: 'mistral-small-2603',
//   temperature: 0,
// });

// // 5. Agent: same wiring as the course's sql_agent2.ts (default export + checkpointer = Studio works).
// const agent = createAgent({
//   model: llm,
//   tools: [retrieveCorpus],
//   systemPrompt: `You are a careful guide to a corpus of documents about Happiness.
// Rules:
// - Call retrieve_happiness_corpus before answering any question about the documents.
// - Base every answer only on the returned passages. If the document does not contain the answer, say so.
// - Cite the PDF source and page when available; cite JSON metadata by title or file name.`,
//   checkpointer: new MemorySaver(),
// });

// export default agent;

package com.datastax.astra.test.unit.core;

import com.datastax.astra.client.collections.Collection;
import com.datastax.astra.client.collections.CollectionOptions;
import com.datastax.astra.client.collections.commands.cursor.CollectionFindAndRerankCursor;
import com.datastax.astra.client.collections.commands.options.CollectionFindAndRerankOptions;
import com.datastax.astra.client.collections.definition.documents.Document;
import com.datastax.astra.client.core.commands.Command;
import com.datastax.astra.client.core.hybrid.Hybrid;
import com.datastax.astra.client.core.options.BaseOptions;
import com.datastax.astra.client.core.options.DataAPIClientOptions;
import com.datastax.astra.client.core.query.Filter;
import com.datastax.astra.client.core.query.Sort;
import com.datastax.astra.client.core.rerank.RerankServiceOptions;
import com.datastax.astra.client.databases.Database;
import com.datastax.astra.client.databases.DatabaseOptions;
import com.datastax.astra.internal.api.DataAPIData;
import com.datastax.astra.internal.api.DataAPIResponse;
import com.datastax.astra.internal.serdes.collections.DocumentSerializer;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;


public class FindAndRerankSerializationTest {

    static final DocumentSerializer SERIALIZER = new DocumentSerializer();

    @Test
    public void should_serialize_hybrid() {
        // INSERTING - SAME TEXTS
        // {
        //	 "_id": "1"
        //	 "$hybrid" : "vectorize and bm25 this text pls",
        // }
        Document doc1 =  new Document(1).hybrid(new Hybrid("text"));
        Assertions.assertEquals("{\"_id\":1,\"$hybrid\":\"text\"}",
        //Assertions.assertEquals("{\"_id\":1,\"$hybrid\":{\"$vectorize\":\"text\",\"$lexical\":\"text\"}}",
                SERIALIZER.marshall(doc1));

        //
        // {
        //   "_id": "1"
        //   "$vectorize" : "vectorize and bm25 this text pls",
        //   "$lexical" : "vectorize and bm25 this text pls",
        // }
        Document doc2 = new Document(2)
                .vectorize("vvv")
                .lexical("lll");
        Assertions.assertEquals("{\"_id\":2,\"$vectorize\":\"vvv\",\"$lexical\":\"lll\"}",
                SERIALIZER.marshall(doc2));

        // INSERTING - DIFFERENT TEXTS
        // $hybrid as an object, that sets both the $vectorize and $lexical as diff fields
        // {
        //   "_id": "1"
        //   "$hybrid": {
        //      "$vectorize": "i like cheese",
        //      "$lexical" : "cheese"
        //    }
        // }
        Document doc3 =  new Document(3).hybrid(new Hybrid().vectorize("vvv").lexical("lll"));
        Assertions.assertEquals("{\"_id\":3,\"$hybrid\":{\"$vectorize\":\"vvv\",\"$lexical\":\"lll\"}}",
                SERIALIZER.marshall(doc3));
    }

    @Test
    public void should_serialize_findAndRerank_rerank_override() {
        RerankServiceOptions rerank = new RerankServiceOptions()
                .provider("nvidia")
                .modelName("nvidia/llama-3.2-nv-rerankqa-1b-v2")
                .authentication(Map.of("providerKey", "rk"))
                .parameters(Map.of("truncate", "END"));

        CapturingCollection collection = new CapturingCollection();
        CollectionFindAndRerankCursor<Document, Document> cursor = new CollectionFindAndRerankCursor<>(
                collection,
                new Filter(),
                new CollectionFindAndRerankOptions().sort(Sort.hybrid("what is a dog?")),
                Document.class)
                .rerank(rerank);

        cursor.fetchNextPage();

        String jsonCommand = SERIALIZER.marshall(collection.command);
        Assertions.assertTrue(jsonCommand.contains("\"options\":{\"rerank\""));
        Assertions.assertTrue(jsonCommand.contains("\"provider\":\"nvidia\""));
        Assertions.assertTrue(jsonCommand.contains("\"modelName\":\"nvidia/llama-3.2-nv-rerankqa-1b-v2\""));
        Assertions.assertTrue(jsonCommand.contains("\"authentication\":{\"providerKey\":\"rk\"}"));
        Assertions.assertTrue(jsonCommand.contains("\"parameters\":{\"truncate\":\"END\"}"));
    }

    private static class CapturingCollection extends Collection<Document> {

        private Command command;

        private CapturingCollection() {
            super(new Database("http://localhost:8181",
                            new DatabaseOptions("token", new DataAPIClientOptions())),
                    "books",
                    new CollectionOptions("token", new DataAPIClientOptions()),
                    Document.class);
        }

        @Override
        public DataAPIResponse runCommand(Command command, BaseOptions<?> overridingOptions) {
            this.command = command;
            DataAPIData data = new DataAPIData();
            data.setDocuments(List.of());
            DataAPIResponse response = new DataAPIResponse();
            response.setData(data);
            response.setSerializer(SERIALIZER);
            return response;
        }
    }

}


class QueryExpander:

    SYNONYMS = {
        "llm": [
            "large language model",
            "language model",
            "generative AI"
        ],
        "external knowledge": [
            "retrieved documents",
            "contextual information",
            "document retrieval"
        ],
        "patterns": [
            "patterns in data",
            "machine learning"
        ],
        "automate": [
            "automation",
            "automated tasks"
        ]
    }

    def expand(self, query):

        expanded_terms = [query]

        normalized_query = query.lower()

        for term, synonyms in self.SYNONYMS.items():

            if term in normalized_query:

                expanded_terms.extend(synonyms)

        return " ".join(expanded_terms)


from semantic_search.query_expander import QueryExpander


def test_query_expansion():

    expander = QueryExpander()

    query = "How can an LLM use external knowledge?"

    expanded_query = expander.expand(query)

    assert "large language model" in expanded_query

    assert "retrieved documents" in expanded_query

    assert query in expanded_query

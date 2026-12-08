from neo4j import GraphDatabase

# presumes locally hosted Neo4j db
driver = GraphDatabase.driver("bolt://localhost:7687",
                              auth=("neo4j", "password"))

def create_tech_graph(tx):
    """Create a small knowledge graph of tech companies and people."""
    # create entities and relationships
    tx.run("""
        CREATE (anthropic:Company {name: 'Anthropic', founded: 2021})
        CREATE (openai:Company {name: 'OpenAI', founded: 2015})
        CREATE (stanford:University {name: 'Stanford', founded: 1885})

        CREATE (dario:Person {name: 'Dario Amodei'})
        CREATE (sam:Person {name: 'Sam Altman'})

        CREATE (claude:Product {name: 'Claude', released: 2023})
        CREATE (gpt4:Product {name: 'GPT-4', released: 2023})

        CREATE (dario)-[:FOUNDED]->(anthropic)
        CREATE (sam)-[:CEO_OF]->(openai)
        CREATE (dario)-[:ATTENDED]->(stanford)
        CREATE (sam)-[:ATTENDED]->(stanford)
        CREATE (anthropic)-[:CREATED]->(claude)
        CREATE (openai)-[:CREATED]->(gpt4)
        CREATE (dario)-[:WORKED_AT]->(openai)
    """)

with driver.session() as session:
    session.execute_write(create_tech_graph)

def find_founder_alma_mater(tx, company_name):
    """Multi-hop query: find where the founder of a company studied."""
    result = tx.run("""
        MATCH (c:Company {name: $company_name})
              <-[:FOUNDED]-(p:Person)
              -[:ATTENDED]->(u:University)
        RETURN p.name AS founder, u.name AS university, u.founded AS year
    """, company_name=company_name)
    return result.single()

def find_common_background(tx):
    """Find people who attended the same university, avoiding duplicates."""
    result = tx.run("""
        MATCH (p1:Person)-[:ATTENDED]->(u:University)
              <-[:ATTENDED]-(p2:Person)
        WHERE p1.name < p2.name
        RETURN p1.name AS person1, p2.name AS person2,
               u.name AS university
    """)
    return list(result)

with driver.session() as session:
    # query 1: who founded Anthropic and where did they study?
    result = session.execute_read(find_founder_alma_mater, "Anthropic")
    print(f"{result['founder']} founded Anthropic, "
          f"studied at {result['university']} (founded {result['year']})")
    # output: Dario Amodei founded Anthropic,
    #  studied at Stanford (founded 1885)

    # query 2: who shares educational background?
    connections = session.execute_read(find_common_background)
    for conn in connections:
        print(f"{conn['person1']} and {conn['person2']} "
              f"both attended {conn['university']}")
    # Output: Dario Amodei and Sam Altman both attended Stanford

driver.close()

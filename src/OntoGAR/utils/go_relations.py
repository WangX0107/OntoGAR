EDGE_RELATION_TO_ID = {'is_a': 0, 'part_of': 1, 'other': 2, 'no_direct_edge': 3}

def edge_relation_id(relation: str) -> int:
    return EDGE_RELATION_TO_ID.get(relation, EDGE_RELATION_TO_ID['other'])
__all__ = ['EDGE_RELATION_TO_ID', 'edge_relation_id']

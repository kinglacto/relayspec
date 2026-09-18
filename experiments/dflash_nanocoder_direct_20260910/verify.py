"""Artifact agreement audit; does not replace vLLM's speculative verifier."""
def agrees(reference,row):
 return (reference['group_id'],reference['output_ids'],reference['finish_reason'])==(row['group_id'],row['output_ids'],row['finish_reason'])

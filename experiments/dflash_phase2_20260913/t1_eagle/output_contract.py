"""Report the requested response prefix, retaining upstream raw tokens separately."""
def response_prefix(tokens, cap, eos):
 out=list(tokens[:cap])
 if eos in out:out=out[:out.index(eos)+1]
 return out

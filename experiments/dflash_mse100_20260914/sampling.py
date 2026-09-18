def select_positions(token_hash,prompt_length,length,segment):
 assert segment=='prompt_response' and 0<=prompt_length<length
 return list(range(length))

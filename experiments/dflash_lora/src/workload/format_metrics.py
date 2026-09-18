"""Declared local subtitle-format diagnostics, not author verifier or fidelity."""
def measure(source,output):
 expected=len(source.splitlines());lines=output.splitlines()
 return {'expected_lines':expected,'output_lines':len(lines),'line_count_matches':len(lines)==expected,'overlength_lines':sum(len(x)>42 for x in lines),'empty_lines':sum(not x.strip() for x in lines),'format_pass':len(lines)==expected and all(x.strip() and len(x)<=42 for x in lines)}
def check():
 assert measure('A\nB','Hola.\nAdiós.\n')['format_pass']
 assert measure('A','á'*42)['format_pass'] and not measure('A','á'*43)['format_pass']
 for bad in ['Hola.','Hola.\n\nAdiós.','Here is the translation:\nHola.\nAdiós.','```\nHola.\nAdiós.\n```']:
  assert not measure('A\nB',bad)['format_pass']
 assert measure('A\nB','Hola.\r\nAdiós.\r\n')['format_pass']
if __name__=='__main__':check();print('Declared format contract checks passed; no fidelity validation')

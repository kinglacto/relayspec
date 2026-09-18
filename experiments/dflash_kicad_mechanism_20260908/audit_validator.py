"""Bounded upstream verifier audit; discrepancies block quality-label scaling."""
from pathlib import Path
import sys,json,dataclasses
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'upstream'))
from erc_validator import run_erc
# Fully connected passive 3.3V divider with source/output/ground connector.
GOOD='''(export (version "E") (design (source "divider.kicad_sch"))
 (components
  (comp (ref "R1") (value "10k") (footprint "Resistor_SMD:R_0603_1608Metric"))
  (comp (ref "R2") (value "10k") (footprint "Resistor_SMD:R_0603_1608Metric"))
  (comp (ref "J1") (value "Conn_01x03") (footprint "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical")))
 (nets
  (net (code "1") (name "+3V3") (node (ref "J1") (pin "1")) (node (ref "R1") (pin "1")))
  (net (code "2") (name "OUT") (node (ref "R1") (pin "2")) (node (ref "R2") (pin "1")) (node (ref "J1") (pin "2")))
  (net (code "3") (name "GND") (node (ref "R2") (pin "2")) (node (ref "J1") (pin "3")))))'''
def main():
 cases=[('valid_divider',GOOD,True),('equivalent_whitespace',GOOD.replace(') (',')\n('),True),('empty','',False),('truncated',GOOD[:-12],False),('unknown_component',GOOD.replace('(node (ref "J1") (pin "3"))','(node (ref "J99") (pin "3"))'),False),('invalid_prose','Here is a circuit without a netlist.',False),('unclosed_quote',GOOD.replace('"divider.kicad_sch"','"divider.kicad_sch'),False)]
 results=[]
 for name,text,expected in cases:
  out=run_erc(text);results.append(dict(name=name,input=text,expected_valid=expected,observed=dataclasses.asdict(out),actual_valid=out.is_valid,agrees=out.is_valid==expected))
 d={'cases':results,'passed':all(x['agrees'] for x in results),'scope':'Upstream structural validator only, not requested circuit functionality. Human audit required.'}
 (R/'validation/validator.json').write_text(json.dumps(d,indent=2)+'\n')
 for x in results:print(x['name'],x['agrees'],x['actual_valid'],x['observed']['score'],x['observed']['errors'])
if __name__=='__main__':main()

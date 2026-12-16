"""Exam solution output is distinct from tool/revision audit records."""

EXAM_ANSWER_CONTRACT = '''Output a standalone exam solution, not a report about producing the solution. Include the selected answer and the explanations, derivations, calculations, assumptions, labelled diagrams or tables needed to answer the original question. A mathematical or technical justification must explain the result itself.
For requested plots or drawings, use a compact labelled schematic (at most 20 rows and 80 columns), with key coordinates, curve trends, equations or a circuit connection list where helpful. These are presentation bounds, not a limit on necessary explanations or multiple distinct requested figures. Do not approximate smooth curves using ever-growing whitespace, endlessly repeated axis rows, or large character rasters. Describe any feature that cannot be drawn compactly in words.
Use applicable evidence to correct errors or fill relevant omissions. Preserve correct content. If no substantive correction or addition is justified, return the existing exam solution without announcing that it was retained.
Do not append a source-validation or revision postscript: no statements that sources agree with the initial answer, no account of checking or keeping a draft, no tool-use narrative, no source inventory, and no claims that the answer is ready, complete, verified or supported merely because a search found no contradiction. Those assessments belong in separate workflow audit records, not the exam answer.
Do not print internal passage/tool IDs or add citations solely to document tool use. Include references only if the original question requests them or attribution is necessary for the answer itself. Disclose uncertainty about an unresolved original condition or conclusion when material, rather than narrating workflow success or failure. Do not provide private internal deliberation.'''


def is_exam_answer_node(label):
    return label.startswith('initial_answer') or label in ('answer_revision','final_answer','final')


def plain_text_instruction(prompt,label,limit):
    guidance='Give one committed solution with the working required by the question. Be concise; do not repeat derivations, restate the question, or narrate reconsideration. Stop once the requested solution is complete.' if is_exam_answer_node(label) else 'Return only the public content requested by this node, concisely and once. Do not turn an advisory check into a full exam solution or narrate private deliberation.'
    instruction=prompt+'\n'+guidance
    if is_exam_answer_node(label) and EXAM_ANSWER_CONTRACT not in instruction:
        instruction+='\n\n'+EXAM_ANSWER_CONTRACT
    return instruction

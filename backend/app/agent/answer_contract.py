"""Conservative output checks and verbatim evidence focusing."""
import re
from app.agent.understanding import fold


def checked_answer(question: str, answer: str) -> str:
    """Never present a bare number as a verified explanation."""
    if not answer.strip():
        return "Chưa đủ thông tin để trả lời yêu cầu này. Bạn bổ sung mục dữ liệu hoặc điều kiện cần kiểm tra nhé."
    text = fold(question)
    explanation = re.search(r'\b(?:cach tinh|cong thuc|tinh sao|tinh gpa ntn)\b', text)
    structure = re.search(r'=|Σ|\b(?:bước|nhân|chia|tổng|trọng số|chưa|không|thiếu|cần thêm)\b', answer, re.I)
    if explanation and not structure:
        return answer + "\n\nPhần trên chưa giải thích đủ cách tính. Mình chưa xác minh được công thức từ nguồn hiện có."
    return answer


def focused_excerpt(question: str, text: str) -> str:
    """Select complete lettered subclauses, retaining their full conditions."""
    if re.search(r'\b(?:tat ca|day du|toan bo|dieu kien|so sanh)\b', fold(question)):
        return text
    sections = re.split(r'(?<!\w)(?=[a-zđ]\)\s)', text)
    if len(sections) < 3:
        return text
    terms = set(re.findall(r'\w+', fold(question))) - set('cua toi minh em la gi thi sao bao nhieu cach tinh ve'.split())
    if not terms:
        return text
    scored = [(len(terms & set(re.findall(r'\w+', fold(s)))), i, s) for i, s in enumerate(sections[1:])]
    best = max(score for score, _, _ in scored)
    selected = [s for score, _, s in scored if score == best and score >= 2]
    return '\n'.join(selected) if len(selected) == 1 else text


def missing_requirements(question: str, answer: str) -> list[str]:
    """Lexical coverage is a conservative signal, not semantic verification."""
    from app.agent.user_action import split_requests
    missing = []
    for part in split_requests(question):
        q = fold(part)
        a = fold(answer)
        subjects = [label for label, pattern in (
            ('GPA', r'gpa|diem trung binh'), ('học phí', r'hoc phi|cong no'),
            ('học bổng', r'hoc bong'), ('lịch thi', r'lich thi'),
        ) if re.search(rf'\b(?:{pattern})\b', q)]
        for subject in subjects:
            pattern = {'GPA': r'gpa|diem trung binh', 'học phí': r'hoc phi|cong no',
                       'học bổng': r'hoc bong', 'lịch thi': r'lich thi'}[subject]
            # Strip headings repeating the user's question: they are not answers.
            body = re.sub(r'^\*\*[^\n]+\*\*\s*$', '', answer, flags=re.M)
            if not re.search(rf'\b(?:{pattern})\b', fold(body)):
                missing.append(subject)
    return list(dict.fromkeys(missing))


def finalize_response(question: str, response):
    """Run the same final presentation checks for Web and Portal responses."""
    original = response.answer
    missing = missing_requirements(question, original)
    response.answer = checked_answer(question, original)
    if missing:
        response.answer += '\n\nChưa xác minh đủ phần: ' + ', '.join(missing) + '. Bạn muốn làm rõ phần nào trước?'
        if hasattr(response, 'status') and response.status == 'ok':
            response.status = 'partial'
    # Never shorten conditions or exceptions based on lexical matches. Keep all
    # original evidence in sources and label the compact view as incomplete.
    if response.sources and not getattr(response, "live_sources", []) and len(response.answer) > 1800 and not re.search(
        r'\b(?:tat ca|day du|toan bo|chi tiet|so sanh)\b', fold(question)
    ):
        blocks = re.split(r'\n\s*\n', response.answer)
        if len(blocks) > 2:
            terms = set(re.findall(r'\w+', fold(question))) - set('toi cua la gi thi sao va cach'.split())
            candidates = [(len(terms & set(re.findall(r'\w+', fold(block)))), i, block)
                          for i, block in enumerate(blocks) if 20 <= len(block) <= 1000]
            if candidates:
                _, _, selected = max(candidates, key=lambda item: (item[0], -item[1]))
                # Preserve the complete original response as evidence for inspection.
                response.answer = selected + '\n\nĐây là phần liên quan được trích chọn, chưa phải toàn bộ điều kiện. Xem căn cứ đầy đủ trong nguồn đính kèm.'
                if missing:
                    response.answer += '\nChưa xác minh đủ phần: ' + ', '.join(missing) + '.'
    return response

# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "/app")
from backend.faq.faq_system import get_faq_system
fs = get_faq_system()
bm = fs.bm25_search
print("VERSION=", bm.answer_version)
ans, need = bm.search("五香料汁多少钱？")
print("ANS_OK=", ans is not None and "五香料汁" in ans)
print("KEY=", f"deli:answer:{bm.answer_version}:五香料汁多少钱？")

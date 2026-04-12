### Note:
Every feature works apart from round robin groupchat of interviewer and candidate, facing timeout in open router LLMs, unable to fine tune timeout, and print question. Given some time it would have been done.

# 🚀 Domain-Specific Agentic Interview System  
### One-Page Abstract (Hackathon Showcase)

---

## 🧠 Overview  
This project presents a **Domain-Specific Agentic AI Interviewer** that dynamically adapts its behavior based on the selected career path—**Consulting** or **Engineering**. Unlike generic interview bots, this system reconfigures its questioning strategy, evaluation rubric, and feedback pipeline in real time using a modular multi-agent architecture.

---

## 🎯 Problem Statement  
Traditional interview preparation tools fail to capture the **fundamental differences between domains**:

- **Consulting** → structured thinking (MECE), hypothesis-driven reasoning, business acumen  
- **Engineering** → algorithmic rigor, system design thinking, debugging ability  

This system bridges that gap by building an **adaptive AI interviewer that understands domain-specific expectations**.

---

## ⚙️ System Architecture  

### 🔄 Multi-Agent Pipeline

1. **Domain Router**  
   Selects interview mode (Consulting / Engineering)

2. **Interviewer Agent (Gemini API)**  
   - Loads domain-specific benchmark (rubric)  
   - Fetches live question bank from web (JSON URLs)  
   - Conducts adaptive interview  
   - Outputs structured `MARKING_REPORT`

3. **HR Evaluator Agent (DeepSeek API)**  
   - Validates interview performance  
   - Cross-references candidate resume  
   - Generates hiring recommendation (`Strong Hire / Hire / No Hire`)

4. **Feedback Agent**  
   - Produces sanitized candidate feedback  
   - Hides internal scoring logic  
   - Focuses on actionable improvement  

5. **Tool Layer**  
   - PDF report generation (HR + Candidate)  
   - Email dispatch (SMTP)  
   - JSON-based state handoff between agents  

---

## 📊 Key Features  

### 🧭 Domain Awareness
- **Consulting Mode**  
  - Case interviews  
  - MECE frameworks  
  - Business insights  

- **Engineering Mode**  
  - DSA / system design  
  - Edge case handling  
  - Complexity analysis  

---

### 📚 Live Knowledge Integration
- Fetches real interview content from:
  - Consulting case libraries (via HTTPS JSON)
  - LeetCode-style DSA problems  

---

### 🧮 Benchmark-Driven Evaluation
- Uses structured JSON rubric:
  - Weighted criteria  
  - Communication metrics  
  - Grading rules  
- Ensures **consistent, explainable scoring**

---

### 🔁 Robust Agent Orchestration
- Agents communicate via JSON artifacts  
- Includes:
  - Timeout handling  
  - Retry-safe execution  
  - Deterministic fallback for all stages  
- Prevents pipeline failure even if LLM stalls  

---

### 📄 Automated Reporting
- Generates:
  - HR evaluation report (detailed)
  - Candidate feedback (sanitized)
- Exports both as **PDF**
- Sends via **email automatically**

---

### 🧪 Deploy-Ready Engineering
- `.env` based configuration (API keys, URLs, SMTP)
- Modular file structure
- Logging + debug traces
- CLI + non-interactive safe execution
- Works in local, container, or hackathon demo setups

---

## 🧠 Innovation Highlights
- True **agentic workflow** (not just prompt chaining)  
- **Domain-specific reasoning control**  
- **Structured evaluation** (no hallucinated scoring)  
- **Fail-safe design with deterministic fallbacks**  
- Real-world integration (email, PDFs, APIs)

---

## 🚀 Impact  
This system can be extended into:

- AI-powered mock interview platforms  
- Campus hiring automation tools  
- Personalized career coaching assistants  
- Enterprise HR screening systems  

---

## 🏁 Conclusion  
This project demonstrates how **agentic AI systems can evolve beyond generic chatbots** into structured, domain-aware evaluators capable of simulating real-world interview environments—reliably, explainably, and at scale.

---

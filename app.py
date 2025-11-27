from flask import Flask, request, jsonify, render_template
import pandas as pd
import os
import re
import hashlib
from difflib import SequenceMatcher
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
try:
    from openai import OpenAI
except Exception:
    OpenAI = None
try:
    from groq import Groq
except Exception:
    Groq = None

app = Flask(__name__)

# Paths to datasets (adjust if you move files)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COMPLIANCE_CSV = os.path.join(BASE_DIR, 'Enhanced_Healthcare_Legal_Compliance_Dataset.csv')
CHATBOT_CSV = os.path.join(BASE_DIR, 'Healthcare_Legal_Chatbot_10000.csv')

load_dotenv()

# LLM provider selection (openai or groq)
LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'openai').lower()

# OpenAI
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
openai_client = None
if LLM_PROVIDER == 'openai' and OPENAI_API_KEY and OpenAI is not None:
    try:
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception:
        openai_client = None

# Groq
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
GROQ_MODEL = os.getenv('GROQ_MODEL', 'llama-3.1-8b-instant')
groq_client = None
if LLM_PROVIDER == 'groq' and GROQ_API_KEY and Groq is not None:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None

# Dataset loading is now disabled - using API instead
# Uncomment below if you want to use datasets as fallback
# compliance_df = pd.read_csv(COMPLIANCE_CSV)
# chatbot_df = pd.read_csv(CHATBOT_CSV)

# Initialize empty dataframes to avoid errors
compliance_df = pd.DataFrame()
chatbot_df = pd.DataFrame()

# Embedding model is no longer needed for dataset search, but kept for potential future use
# emb_model = SentenceTransformer('all-MiniLM-L6-v2')


def _try_llm_chat_json(system_prompt: str, user_prompt: str):
    import json as _json
    try:
        if LLM_PROVIDER == 'groq' and groq_client is not None:
            resp = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            txt = resp.choices[0].message.content
            return _json.loads(txt)
        if LLM_PROVIDER == 'openai' and openai_client is not None:
            resp = openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            txt = resp.choices[0].message.content
            return _json.loads(txt)
    except Exception:
        return None
    return None


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def find_best_compliance(profession: str, industry: str, business_type: str):
    p = (profession or '').strip()
    i = (industry or '').strip()
    b = (business_type or '').strip()
    
    # Compose a semantic query with more specific context based on profession
    if p.lower() == 'doctor':
        # For doctors, focus on clinical practice, patient care, and hospital operations
        query = f"Professional guidelines and legal requirements for {p}s in {b} setting. "
        query += f"Focus on clinical practice, patient care, medical procedures, and hospital operations. "
        query += f"Include relevant {i} regulations and compliance requirements."
    else:
        query = f"Profession: {p}; Industry: {i}; Business Type: {b}. Need compliance updates, steps, impact, acts, citations."
    
    # Encode the query for semantic search
    query_emb = emb_model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
    
    # First, try to find exact matches for profession, industry, and business type
    exact_matches = []
    for idx, r in enumerate(comp_meta):
        r_p = str(r.get('Profession', '')).strip().lower()
        r_i = str(r.get('Industry', '')).strip().lower()
        r_b = str(r.get('Business Type', '')).strip().lower()
        
        # Skip pharmacy-related updates for non-pharmacist roles
        if p.lower() != 'pharmacist' and ('pharmacy' in r_p.lower() or 'pharmacy' in r_b.lower()):
            continue
            
        # Skip doctor-specific updates for non-doctor roles
        if p.lower() != 'doctor' and ('doctor' in r_p.lower() or 'physician' in r_p.lower()):
            continue
            
        # Calculate match score (higher is better)
        score = 0
        if p.lower() and p.lower() in r_p:
            score += 3  # Higher weight for profession match
        if i.lower() and i.lower() in r_i:
            score += 2  # Medium weight for industry match
        if b.lower() and b.lower() in r_b:
            score += 2  # Medium weight for business type match
            
        if score > 0:  # Only include if at least one field matches
            exact_matches.append((idx, r, score))
    
    # If we have exact matches, use those
    if exact_matches:
        evidence = []
        best_row = None
        best_sim = -1
        
        # Sort exact matches by score (highest first) and take top 10
        exact_matches.sort(key=lambda x: x[2], reverse=True)
        
        for idx, r, score in exact_matches[:10]:  # Limit to top 10 exact matches
            # Get all relevant text for semantic matching with profession-specific weighting
            profession = r.get('Profession', '').lower()
            
            # For doctor-related content, give more weight to clinical and patient care aspects
            if p.lower() == 'doctor':
                text_parts = [
                    f"Profession: {r.get('Profession', '')} " * 3,  # Higher weight
                    f"Industry: {r.get('Industry', '')} " * 2,      # Medium weight
                    f"Business Type: {r.get('Business Type', '')} " * 2,  # Medium weight
                    f"Legal Update: {r.get('Legal Update', '')}",
                    f"Compliance Steps: {r.get('Compliance steps', '')}",
                    f"Impact: {r.get('Impact Analysis', '')}",
                    f"Act: {r.get('Legal Act', '')}",
                    # Add more weight to clinical terms for doctors
                    ("clinical patient care treatment procedure medical diagnosis hospital" 
                     if 'doctor' in profession or 'physician' in profession else "")
                ]
            else:
                text_parts = [
                    f"Profession: {r.get('Profession', '')}",
                    f"Industry: {r.get('Industry', '')}",
                    f"Business Type: {r.get('Business Type', '')}",
                    f"Legal Update: {r.get('Legal Update', '')}",
                    f"Compliance Steps: {r.get('Compliance steps', '')}",
                    f"Impact: {r.get('Impact Analysis', '')}",
                    f"Act: {r.get('Legal Act', '')}"
                ]
            
            # Calculate semantic similarity
            text = ' '.join(text_parts)
            text_emb = emb_model.encode([text], convert_to_tensor=True, normalize_embeddings=True)
            semantic_sim = float(util.cos_sim(query_emb, text_emb).cpu().numpy().flatten()[0])
            
            # Adjust weights based on profession and content type
            if p.lower() == 'doctor':
                # For doctors, give more weight to exact profession matches
                profession_match = 1.0 if p.lower() in str(r.get('Profession', '')).lower() else 0.0
                business_match = 1.0 if b.lower() in str(r.get('Business Type', '')).lower() else 0.0
                
                # Penalize telemedicine content for general doctor queries
                content = str(r.get('Legal Update', '') + ' ' + str(r.get('Compliance steps', ''))).lower()
                telemedicine_penalty = 0.7 if 'telemed' in content or 'video consult' in content else 1.0
                
                # Calculate final score with adjustments
                sim_score = (score * 0.7 + profession_match * 0.2 + business_match * 0.1) * semantic_sim * telemedicine_penalty
            else:
                # Default weights for other professions
                sim_score = (score * 0.6) + (semantic_sim * 0.4)
            
            if sim_score > best_sim:
                best_sim = sim_score
                best_row = r
                
            evidence.append({
                'id': int(r.get('ID', -1)) if pd.notna(r.get('ID', None)) else None,
                'profession': str(r.get('Profession', '')),
                'industry': str(r.get('Industry', '')),
                'business_type': str(r.get('Business Type', '')),
                'legal_update': str(r.get('Legal Update', '')),
                'impact_analysis': str(r.get('Impact Analysis', '')),
                'citations': str(r.get('Citations', '')),
                'legal_act': str(r.get('Legal Act', '')),
                'act_section': str(r.get('Act Section', '')),
                'similarity': sim_score
            })
            
            if len(evidence) >= 3:
                break
                
        if best_row is not None:
            return best_row, evidence, 'exact'
    
    # If no exact matches or not enough evidence, fall back to filtered semantic search
    evidence = []
    seen = set()
    used_sections = set()
    best_row = None
    best_sim = -1
    
    # Get all items and filter by profession/industry/business type
    all_items = []
    for idx, r in enumerate(comp_meta):
        r_p = str(r.get('Profession', '')).strip().lower()
        r_i = str(r.get('Industry', '')).strip().lower()
        r_b = str(r.get('Business Type', '')).strip().lower()
        
        # Skip pharmacy-related updates for non-pharmacist roles
        if p.lower() != 'pharmacist' and ('pharmacy' in r_p or 'pharmacy' in r_b):
            continue
            
        # Skip doctor-specific updates for non-doctor roles
        if p.lower() != 'doctor' and ('doctor' in r_p or 'physician' in r_p):
            continue
            
        all_items.append((idx, r))
    
    # If we have filtered items, use them; otherwise use all
    items_to_search = all_items if all_items else list(enumerate(comp_meta))
    
    # Calculate similarity scores for filtered items
    filtered_indices = [idx for idx, _ in items_to_search]
    filtered_emb = comp_emb[filtered_indices]
    sim_scores = util.cos_sim(query_emb, filtered_emb).cpu().numpy().flatten()
    
    # Sort by similarity score (highest first)
    sorted_items = sorted(zip(items_to_search, sim_scores), key=lambda x: x[1], reverse=True)
    top_items = [item for item, _ in sorted_items[:20]]  # Take top 20 for further filtering
    
    for idx, r in top_items:
        # Skip if we already have enough evidence
        if len(evidence) >= 3:
            break
            
        # Skip if this is a pharmacy-related update for non-pharmacists
        r_p = str(r.get('Profession', '')).strip().lower()
        r_b = str(r.get('Business Type', '')).strip().lower()
        if p.lower() != 'pharmacist' and ('pharmacy' in r_p or 'pharmacy' in r_b):
            continue
            
        # Skip doctor-specific updates for non-doctors
        if p.lower() != 'doctor' and ('doctor' in r_p or 'physician' in r_p):
            continue
            
        # Prepare text for similarity with profession-specific weighting
        profession = r.get('Profession', '').lower()
        
        if p.lower() == 'doctor':
            # For doctors, emphasize clinical and patient care aspects
            text_parts = [
                f"Profession: {r.get('Profession', '')} " * 3,  # Higher weight
                f"Industry: {r.get('Industry', '')} " * 2,      # Medium weight
                f"Business Type: {r.get('Business Type', '')} " * 2,  # Medium weight
                f"Legal Update: {r.get('Legal Update', '')}",
                f"Compliance Steps: {r.get('Compliance steps', '')}",
                f"Impact: {r.get('Impact Analysis', '')}",
                f"Act: {r.get('Legal Act', '')}",
                # Add more weight to clinical terms for doctors
                ("clinical patient care treatment procedure medical diagnosis hospital" 
                 if 'doctor' in profession or 'physician' in profession else "")
            ]
            
            # Penalize telemedicine content for general doctor queries
            content = str(r.get('Legal Update', '') + ' ' + str(r.get('Compliance steps', ''))).lower()
            if 'telemed' in content or 'video consult' in content:
                text_parts.append("telemedicine video consultation remote")  # Add telemedicine context but don't emphasize
        else:
            text_parts = [
                f"Profession: {r.get('Profession', '')}",
                f"Industry: {r.get('Industry', '')}",
                f"Business Type: {r.get('Business Type', '')}",
                f"Legal Update: {r.get('Legal Update', '')}",
                f"Compliance Steps: {r.get('Compliance steps', '')}",
                f"Impact: {r.get('Impact Analysis', '')}",
                f"Act: {r.get('Legal Act', '')}"
            ]
        text = ' '.join(text_parts)
        text_emb = emb_model.encode([text], convert_to_tensor=True, normalize_embeddings=True)
        sim_score = float(util.cos_sim(query_emb, text_emb).cpu().numpy().flatten()[0])
        
        # Skip if similarity is too low
        if sim_score < 0.5:  # Minimum threshold
            continue
            
        sig = (
            str(r.get('Legal Update', '')),
            str(r.get('Legal Act', '')),
            str(r.get('Act Section', '')),
            str(r.get('Citations', '')),
            str(r.get('Profession', '')),
            str(r.get('Industry', '')),
            str(r.get('Business Type', '')),
        )
        
        if sig in seen:
            continue
            
        section = str(r.get('Act Section', ''))
        if section in used_sections:
            continue
            
        seen.add(sig)
        used_sections.add(section)
        
        # Track the best matching row (highest similarity)
        if sim_score > best_sim:
            best_sim = sim_score
            best_row = r
            
        evidence.append({
            'id': int(r.get('ID', -1)) if pd.notna(r.get('ID', None)) else None,
            'profession': str(r.get('Profession', '')),
            'industry': str(r.get('Industry', '')),
            'business_type': str(r.get('Business Type', '')),
            'legal_update': str(r.get('Legal Update', '')),
            'impact_analysis': str(r.get('Impact Analysis', '')),
            'citations': str(r.get('Citations', '')),
            'legal_act': str(r.get('Legal Act', '')),
            'act_section': section,
            'similarity': sim_score  # Use the calculated similarity score
        })
        
        if len(evidence) >= 3:
            break

        # Backfill from global RAG if we still need more
        if len(evidence) < 3:
            q_all_emb = emb_model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
            sims_all = util.cos_sim(q_all_emb, comp_emb).cpu().numpy().flatten()
            order_all = sims_all.argsort()[::-1]
            for gidx in order_all:
                r = comp_meta[int(gidx)]
                sig = (
                    str(r.get('Legal Update', '')),
                    str(r.get('Legal Act', '')),
                    str(r.get('Act Section', '')),
                    str(r.get('Citations', '')),
                    str(r.get('Profession', '')),
                    str(r.get('Industry', '')),
                    str(r.get('Business Type', '')),
                )
                section = str(r.get('Act Section', ''))
                if sig in seen or section in used_sections:
                    continue
                seen.add(sig)
                used_sections.add(section)
                if best_row is None:
                    best_row = r
                evidence.append({
                    'id': int(r.get('ID', -1)) if pd.notna(r.get('ID', None)) else None,
                    'profession': str(r.get('Profession', '')),
                    'industry': str(r.get('Industry', '')),
                    'business_type': str(r.get('Business Type', '')),
                    'legal_update': str(r.get('Legal Update', '')),
                    'impact_analysis': str(r.get('Impact Analysis', '')),
                    'citations': str(r.get('Citations', '')),
                    'legal_act': str(r.get('Legal Act', '')),
                    'act_section': section,
                    'similarity': float(sims_all[int(gidx)])
                })
                if len(evidence) >= 3:
                    break

        if best_row is not None:
            return best_row, evidence, 'exact'
    
    # If we get here, no exact matches were found
    # Return None to indicate no matching record was found
    return None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/options', methods=['GET'])
def api_options():
    # Generate options dynamically using common healthcare professions, industries, and business types
    professions = [
        'Doctor', 'Nurse', 'Pharmacist', 'Therapist', 'Surgeon', 'Physician', 
        'Dentist', 'Veterinarian', 'Radiologist', 'Pathologist', 'Administrator', 
        'Medical Officer', 'Clinical Staff', 'Lab Technician'
    ]
    industries = [
        'Healthcare', 'Telemedicine', 'Pharmacy', 'Insurance', 'Diagnostics', 
        'Wellness', 'Mental Health', 'Pediatric', 'Geriatric', 'Emergency Care',
        'Rehabilitation', 'Public Health', 'Medical Research'
    ]
    business_types = [
        'Hospital', 'Clinic', 'Small Clinic', 'Private Practice', 'Pharmacy', 
        'Rehab Center', 'Diagnostic Center', 'Nursing Home', 'Medical Center',
        'Health Center', 'Urgent Care', 'Specialty Clinic'
    ]
    return jsonify({
        'ok': True,
        'data': {
            'professions': sorted(professions),
            'industries': sorted(industries),
            'business_types': sorted(business_types),
        }
    })


@app.route('/api/compliance', methods=['POST'])
def api_compliance():
    data = request.get_json(silent=True) or request.form
    profession = data.get('profession', '')
    industry = data.get('industry', '')
    business_type = data.get('business_type', '')

    if not profession or not industry or not business_type:
        return jsonify({'ok': False, 'error': 'Profession, industry, and business type are required.'}), 400

    # Use LLM API to generate compliance information
    system_prompt = (
        "You are a healthcare legal compliance expert. Generate compliance information "
        "based on the provided profession, industry, and business type. Return a JSON object with the following keys: "
        "legal_update (string describing recent legal/policy updates in SIMPLE, PLAIN LANGUAGE that anyone can understand), "
        "compliance_steps (string with steps separated by semicolons), "
        "impact_analysis (string describing the impact in SIMPLE, EASY-TO-UNDERSTAND language - explain what it means for the business in plain terms), "
        "citations (string with relevant legal citations), "
        "legal_act (string with the main legal act), act_section (string with relevant section), "
        "legal_terminologies (string with key legal terms), confidence_score (float between 0.5 and 0.95). "
        "IMPORTANT: Write all text in simple, everyday language. Avoid complex legal jargon. Explain things as if talking to a non-lawyer. "
        "Use short sentences and clear explanations. Make it easy for anyone to understand what they need to do and why."
    )
    
    user_prompt = (
        f"Generate compliance information for:\n"
        f"Profession: {profession}\n"
        f"Industry: {industry}\n"
        f"Business Type: {business_type}\n\n"
        f"Provide compliance guidance in SIMPLE, PLAIN LANGUAGE. Explain legal updates and impacts in everyday terms "
        f"that a business owner or healthcare professional can easily understand. Avoid complex legal language. "
        f"Include recent legal updates, required steps, impact analysis (explain what it means in simple terms), "
        f"relevant legal acts and sections, citations, and key terminologies."
    )

    # Check if API client is available
    if not openai_client and not groq_client:
        return jsonify({'ok': False, 'error': 'API client not configured. Please set OPENAI_API_KEY or GROQ_API_KEY in .env file.'}), 500
    
    llm_response = _try_llm_chat_json(system_prompt, user_prompt)
    
    if not llm_response or not isinstance(llm_response, dict):
        return jsonify({'ok': False, 'error': 'Failed to generate compliance information from API. Please check your API key and connection.'}), 500

    # Extract data from LLM response
    legal_update = llm_response.get('legal_update', 'No specific legal update found.')
    compliance_steps_raw = llm_response.get('compliance_steps', '')
    impact_analysis = llm_response.get('impact_analysis', 'No impact analysis available.')
    citations = llm_response.get('citations', 'No citations available.')
    legal_act = llm_response.get('legal_act', 'N/A')
    act_section = llm_response.get('act_section', 'N/A')
    legal_terminologies = llm_response.get('legal_terminologies', 'N/A')
    confidence_score = float(llm_response.get('confidence_score', 0.85))

    # Parse compliance steps - filter out empty strings and clean up
    if compliance_steps_raw:
        normalized = (
            compliance_steps_raw
            .replace('•', ';')
            .replace('‣', ';')
        )
        parts = re.split(r'[;\n\r]+', normalized)
        cleaned = []
        for raw_step in parts:
            if not raw_step:
                continue
            step = raw_step.strip()
            if not step:
                continue
            # Remove leading numbering/bullets like "1.", "2)", "- ", etc.
            step = re.sub(r'^\s*(?:\d+[\).\-\:]*\s+|[-•])', '', step).strip()
            if step:
                cleaned.append(step)
        orig_steps = cleaned
    else:
        orig_steps = []

    # Generate augmented steps
    def role_tuned_steps(role: str, btype: str, industry: str = ''):
        role = (role or '').lower()
        btype = (btype or '').lower()
        industry = (industry or '').lower()
        
        base_steps = [
            'Assign a compliance owner and define RACI (Responsible, Accountable, Consulted, Informed) matrix',
            'Update Standard Operating Procedures (SOPs) to reflect current regulations',
            f'Conduct staff training on updated compliance requirements for {role} roles',
            'Implement and validate technical controls (access management, encryption, audit logging)',
            'Establish a schedule for internal compliance audits and document findings',
            'Develop and maintain a risk assessment and mitigation plan',
            'Review and update consent forms and patient communication materials',
            'Document vendor/partner compliance requirements and validate adherence',
            'Create incident response and breach notification procedures',
            'Establish key performance indicators (KPIs) for compliance monitoring'
        ]
        
        role_specific = []
        if any(x in role for x in ['nurse', 'doctor', 'physician', 'clinical']):
            role_specific.extend([
                'Implement double-verification for high-risk procedures and medications',
                'Ensure complete and accurate clinical documentation practices',
                'Establish clear protocols for abnormal finding escalations',
                'Regularly update clinical staff on medication safety protocols',
                'Implement time-out procedures before invasive procedures'
            ])
        
        if any(x in role for x in ['admin', 'administrative', 'manager']):
            role_specific.extend([
                'Develop and distribute updated policy documentation',
                'Schedule and track compliance training completion',
                'Maintain records of all compliance-related activities',
                'Coordinate with department heads for compliance implementation',
                'Prepare compliance reports for regulatory bodies'
            ])
        
        business_specific = []
        if any(x in btype for x in ['clinic', 'practice', 'hospital']):
            business_specific.extend([
                'Implement patient identification and verification procedures',
                'Establish medication management and reconciliation processes',
                'Develop infection control and prevention protocols',
                'Create emergency preparedness and response plans',
                'Implement patient privacy and confidentiality measures'
            ])
        
        if 'pharmacy' in btype:
            business_specific.extend([
                'Implement medication dispensing verification processes',
                'Establish controlled substance monitoring procedures',
                'Develop medication error reporting and prevention systems',
                'Create protocols for medication storage and handling',
                'Implement patient counseling and education procedures'
            ])
        
        industry_specific = []
        if 'mental health' in industry:
            industry_specific.extend([
                'Develop protocols for patient risk assessment and management',
                'Implement crisis intervention procedures',
                'Establish guidelines for involuntary treatment when necessary',
                'Create discharge planning and follow-up procedures',
                'Develop protocols for working with vulnerable populations'
            ])
        
        if any(x in industry for x in ['pediatric', 'geriatric', 'elderly']):
            industry_specific.extend([
                'Implement age-appropriate care protocols',
                'Develop family involvement and communication procedures',
                'Establish abuse and neglect reporting procedures',
                'Create transition of care plans for different life stages',
                'Implement special considerations for consent and decision-making'
            ])
        
        all_steps = role_specific + business_specific + industry_specific + base_steps
        seen = set()
        unique_steps = []
        for step in all_steps:
            if step and step.strip() and step not in seen:
                seen.add(step)
                unique_steps.append(step.strip())
        
        return unique_steps[:15]

    # Build augmented steps list - filter out empty strings
    augmented = [s for s in orig_steps if s and len(s.strip()) > 0]
    tuned_extra = role_tuned_steps(profession, business_type, industry)
    for e in tuned_extra:
        if e and e.strip() and e not in augmented:
            augmented.append(e.strip())
    
    # Ensure all steps are non-empty strings
    augmented = [s for s in augmented if s and len(s.strip()) > 0]

    primary_action = augmented[0] if augmented else 'Document the change, train staff, and track proof of compliance.'

    def pick_compliance_tip(profession: str, industry: str, business_type: str) -> str:
        tips = [
            'Document how you implemented this update and keep proof ready for audits.',
            'Notify staff about the change and track that they acknowledged it.',
            'Update your SOPs and version-control them so changes are easy to trace.',
            'Schedule a mini-audit next quarter to verify this requirement is still met.',
            'Log every patient-facing change in a central register for quick reporting.',
            'Assign a backup owner so this control does not depend on one person.',
            'Add this requirement to your onboarding checklist for new hires.',
        ]
        import hashlib
        seed = f"{profession}|{industry}|{business_type}|tip"
        hash_hex = hashlib.md5(seed.encode()).hexdigest()
        idx = int(hash_hex[:2], 16) % len(tips)
        return tips[idx]

    compliance_tip = pick_compliance_tip(profession, industry, business_type)

    # Format detailed guidance in simple, easy-to-understand language
    detailed_guidance = (
        f"What This Means: {legal_update}\n\n"
        f"How This Affects You: {impact_analysis}\n\n"
        f"Relevant Law: {legal_act} | {act_section}\n\n"
        f"Legal References: {citations}"
    )

    # Calibrate confidence score with variation based on input
    def calibrate(sim: float, profession: str, industry: str, business_type: str) -> int:
        lo_in, hi_in = 0.5, 0.95
        lo_out, hi_out = 60.0, 100.0
        
        # Add variation based on input to avoid always showing same score
        input_hash = hashlib.md5(f"{profession}{industry}{business_type}".encode()).hexdigest()
        # Use hash to create variation: -3 to +3 points
        variation_points = (int(input_hash[:2], 16) % 7) - 3  # -3 to +3
        
        sim = max(lo_in, min(sim, hi_in))
        ratio = (sim - lo_in) / (hi_in - lo_in)
        base_result = lo_out + ratio * (hi_out - lo_out)
        
        # Apply variation
        result = base_result + variation_points
        
        # Ensure result is in valid range
        return max(60, min(100, int(round(result))))
    
    display_conf_pct = calibrate(confidence_score, profession, industry, business_type)
    if display_conf_pct > 95 and confidence_score < 0.9:
        display_conf_pct = min(95, int(confidence_score * 100))

    # Create evidence structure (simulated from API response)
    match_reason = (
        f"Strong match for {profession} in {industry} ({business_type}) targeting "
        f"{legal_act or 'the cited regulation'} requirements."
    )
    evidence = [{
        'id': None,
        'profession': profession,
        'industry': industry,
        'business_type': business_type,
        'legal_update': legal_update,
        'impact_analysis': impact_analysis,
        'citations': citations,
        'legal_act': legal_act,
        'act_section': act_section,
        'similarity': confidence_score,
        'primary_action': primary_action,
        'compliance_tip': compliance_tip,
        'match_reason': match_reason
    }]

    result = {
        'input': {
            'profession': profession,
            'industry': industry,
            'business_type': business_type,
        },
        'output': {
            'legal_update': legal_update,
            'compliance_steps': compliance_steps_raw,
            'augmented_steps': augmented,
            'impact_analysis': impact_analysis,
            'citations': citations,
            'confidence_score': round(confidence_score, 4),
            'confidence_display_percent': display_conf_pct,
            'legal_act': legal_act,
            'act_section': act_section,
            'legal_terminologies': legal_terminologies,
            'detailed_guidance': detailed_guidance,
            'primary_action': primary_action,
            'compliance_tip': compliance_tip,
            'evidence': evidence,
            'mode': 'api',
            'selected_row_id': None,
        }
    }

    return jsonify({'ok': True, 'data': result})


@app.route('/api/chat', methods=['POST'])
def api_chat():
    payload = request.get_json(silent=True) or request.form
    question = (payload.get('question') or '').strip()
    if not question:
        return jsonify({'ok': False, 'error': 'Question is required.'}), 400

    # Use LLM API to generate answer
    system_prompt = (
        "You are a healthcare legal compliance expert chatbot. Answer legal questions about healthcare "
        "regulations, compliance requirements, and related matters. Provide SHORT, CONCISE, and CRISP answers "
        "(2-3 sentences maximum). Be direct and to the point. Return a JSON object with keys: answer (string with "
        "short concise answer - keep it brief), act_or_regulation (string with relevant act/regulation), "
        "confidence_score (float between 0.7 and 0.95), citations (array of 2-3 most relevant legal citations). "
        "Do not write long paragraphs. Keep answers brief and actionable."
    )
    
    user_prompt = f"Question: {question}\n\nProvide a SHORT and CONCISE legal answer (2-3 sentences max) with key citations."

    # Check if API client is available
    if not openai_client and not groq_client:
        return jsonify({'ok': False, 'error': 'API client not configured. Please set OPENAI_API_KEY or GROQ_API_KEY in .env file.'}), 500
    
    llm_response = _try_llm_chat_json(system_prompt, user_prompt)
    
    if not llm_response or not isinstance(llm_response, dict):
        return jsonify({'ok': False, 'error': 'Failed to generate answer from API. Please check your API key and connection.'}), 500

    # Extract data from LLM response
    answer = llm_response.get('answer', 'Unable to generate answer.')
    act_or_regulation = llm_response.get('act_or_regulation', 'N/A')
    confidence_score = float(llm_response.get('confidence_score', 0.85))
    citations = llm_response.get('citations', [])
    if isinstance(citations, str):
        citations = [citations] if citations else []
    elif not isinstance(citations, list):
        citations = []

    def derive_confidence(base: float, seed: str) -> float:
        base = base if base and 0.7 <= base <= 0.95 else 0.85
        hash_hex = hashlib.md5(seed.encode()).hexdigest()
        variation = ((int(hash_hex[:2], 16) % 11) - 5) / 100  # -0.05 to +0.05
        derived = base + variation
        return round(max(0.7, min(0.95, derived)), 3)

    confidence_score = derive_confidence(confidence_score, question)

    # Create answer structure matching the expected format
    answers = [{
        'answer': answer,
        'act_or_regulation': act_or_regulation,
        'confidence_score': confidence_score,
        'similarity': confidence_score
    }]

    combined_answer = answer
    if not combined_answer.endswith('.'):
        combined_answer = combined_answer + '.'

    # Create LLM answer structure
    llm_answer = {
        'answer': answer,
        'citations': citations
    }

    return jsonify({
        'ok': True,
        'data': {
            'question': question,
            'combined_answer': combined_answer,
            'answers': answers,
            'llm_answer': llm_answer,
        }
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

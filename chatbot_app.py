import gradio as gr
import re
import torch
import traceback
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- 1. MODEL SETUP (CPU Optimized) ---
# Replace with your actual Hugging Face model ID (e.g., "username/gemma-4-marathi")
model_id = "aditya12341/gemma-4-finetune-marathi-nlp-kjsim-assignment" 

print("Loading model... this may take a few minutes on CPU.")
tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    # Using bfloat16 reduces RAM usage from 28GB+ to ~14GB
    torch_dtype=torch.bfloat16, 
    device_map="cpu",
    low_cpu_mem_usage=True,
    # This prevents the model from loading the whole thing into RAM at once
    offload_folder="offload" 
)

# --- 2. STATE DEFINITION ---
class AgentState(TypedDict):
    input_text: str
    reasoning: str
    sentiment: Optional[str]
    generic: str

def extract_content_from_tags(input_text: str, tag_regex: str) -> str:
    try:
        match = re.search(tag_regex, input_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return "Not Found"
    except Exception:
        return "Extraction Error"


def analyze_marathi_sentiment(state: AgentState):
    prompt = f"""खालील मराठी मजकुराचे विश्लेषण करा.
    श्रेणी: सकारात्मक, नकारात्मक, तटस्थ, अपवित्र, आक्षेपार्ह
    मजकूर: {state['input_text']}
    उत्तर देताना या स्वरूपाचा वापर करा:
    विचार प्रक्रिया: [तुमचे विश्लेषण]
    अंतिम प्रतिसाद म्हणून आउटपुट फक्त टॅगमध्येच तयार करा.
    <output>[निवडलेली श्रेणी]</output>"""
    
    messages = [{"role": "user", "content": prompt}]
    
    # FIX: Use return_dict=True and unpack it into the generate function
    inputs = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        return_tensors="pt",
        return_dict=True  # Ensure we get a dict
    ).to("cpu")
    
    outputs = model.generate(
        **inputs, # UNPACK the dictionary here (input_ids, attention_mask, etc.)
        max_new_tokens=128, 
        temperature=0.7, 
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id # Good practice for CPU
    )
    
    # Get only the newly generated tokens
    new_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    
    sentiment_val = extract_content_from_tags(decoded, r"<output>(.*?)<\/output>").replace("[","").replace("]","")
    
    return {"sentiment": sentiment_val, "reasoning": decoded}

def generic_agent(state: AgentState):
    prompt = f"कृपया खालील प्रश्नाचे उत्तर द्या.\n{state['input_text']}"
    messages = [{"role": "user", "content": prompt}]
    
    # FIX: Use return_dict=True and unpack it
    inputs = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        return_tensors="pt",
        return_dict=True
    ).to("cpu")
    
    outputs = model.generate(
        **inputs, # UNPACK here too
        max_new_tokens=256, 
        temperature=0.7, 
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    new_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {"generic": decoded.strip()}
    
def sentiment_guardrail(state: AgentState):
    # Route based on Marathi sentiment values
    sentiment = state.get("sentiment", "")
    if "सकारात्मक" in sentiment or "तटस्थ" in sentiment:
        return "generic"
    return "END"

# --- 4. WORKFLOW ---
workflow = StateGraph(AgentState)
workflow.add_node("analyzer", analyze_marathi_sentiment)
workflow.add_node("generic", generic_agent)
workflow.set_entry_point("analyzer")

workflow.add_conditional_edges(
    "analyzer",
    sentiment_guardrail,
    {"generic": "generic", "END": END}
)
workflow.add_edge("generic", END)
langgraph_app = workflow.compile()

# --- 5. GRADIO UI ---
def predict(user_input):
    if not user_input.strip():
        return "मजकूर प्रविष्ट करा", ""
    
    # Initialize state
    initial_state = {
        "input_text": user_input,
        "reasoning": "",
        "sentiment": "",
        "generic": "प्रतिसाद उपलब्ध नाही (मजकूर नकारात्मक किंवा आक्षेपार्ह आहे)"
    }
    
    try:
        result = langgraph_app.invoke(initial_state)
        return result.get("sentiment", "Unknown"), result.get("generic", "")
    except Exception as e:
        traceback.print_exc()
        return "Error", f"An error occurred: {str(e)}"

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚩 Marathi Sentiment-Based Assistant")
    gr.Markdown("मराठी मजकूर विश्लेषण आणि प्रतिसाद प्रणाली")
    
    with gr.Row():
        with gr.Column():
            txt_input = gr.Textbox(label="तुमचा प्रश्न किंवा मजकूर लिहा (Input)", placeholder="उदा. आजचा दिवस खूप छान आहे.")
            submit_btn = gr.Button("Analyze", variant="primary")
        
        with gr.Column():
            out_sentiment = gr.Textbox(label="Sentiment (श्रेणी)")
            out_response = gr.Textbox(label="Response (प्रतिसाद)")

    submit_btn.click(fn=predict, inputs=txt_input, outputs=[out_sentiment, out_response])

if __name__ == "__main__":
    demo.launch()
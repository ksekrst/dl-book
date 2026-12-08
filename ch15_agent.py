from openai import OpenAI
client = OpenAI()

async def inspect_page(url: str):
    """Request a rendered DOM snapshot using a browser tool."""
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "system", "content": "You may call tools when needed."},
            {"role": "user", "content": f"Render this page and return the DOM: {url}"}
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "browser_render",
                    "description": "Render a URL in a headless browser and return the DOM.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"}
                        },
                        "required": ["url"]
                    }
                }
            }
        ]
    )
    return response

async def extract_fields(dom: str):
    """Ask the model to propose selectors using a structured extraction tool."""
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "system", "content": "Analyse the DOM and call tools when needed."},
            {
                "role": "user",
                "content": (
                    f"Given this DOM:\n{dom}\n"
                    "Identify product title, price, and availability. "
                    "Return proposed selectors through the extraction tool."
                )
            }
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "propose_selectors",
                    "description": "Suggest stable selectors for extraction.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title_selector": {"type": "string"},
                            "price_selector": {"type": "string"},
                            "availability_selector": {"type": " string"}
                        },
                        "required": [
                            "title_selector",
                            "price_selector",
                            "availability_selector"
                        ]
                    }
                }
            }
        ]
    )
    return response

async def run_agent(url: str):
    """Simple supervision loop combining both tools."""

    # ask the model to render the page
    dom_response = await inspect_page(url)
    message = dom_response.choices[0].message

    # if the model requested a tool call, execute it
    if message.tool_calls:
        tool_call = message.tool_calls[0]
        # execute the actual browser render (your internal tool)
        dom_text = await actual_browser_render(url)

        # send the tool result back to the model
        followup = client.chat.completions.create(
            model="gpt-5",
            messages=[
                {"role": "system", "content": "You may call tools when needed."},
                {"role": "user", "content": f"Render this page and return the DOM: {url}"},
                message.model_dump(),  # the assistant's tool_calls message
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": dom_text
                }
            ]
        )
    else:
        dom_text = message.content

    # ask the model to propose selectors from the DOM
    selector_response = await extract_fields(dom_text)
    sel_message = selector_response.choices[0].message

    # extract proposed selectors from tool call arguments
    proposed_selectors = None
    if sel_message.tool_calls:
        import json
        proposed_selectors = json.loads(
            sel_message.tool_calls[0].function.arguments
        )

    return {
        "dom_text": dom_text,
        "proposed_selectors": proposed_selectors
    }

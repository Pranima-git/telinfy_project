import asyncio
import json
import logging
import os
from typing import List, Dict, Optional
from datetime import datetime
from contextlib import asynccontextmanager
import re

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# LangChain message types
from langchain_core.messages import HumanMessage, AIMessage

# MCP Client imports for SSE
from mcp import ClientSession
import httpx_sse

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
CEREBRAS_API_URL = "https://api.cerebras.ai/v1/chat/completions"
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "gpt-oss-120b")
MCP_SSE_URL = os.getenv("MCP_SSE_URL", "https://mcp.telinfy.com/sse")


# Custom Memory Class (LangChain-style)
class ConversationBufferMemory:
    """LangChain-style conversation memory using LangChain message types"""
    
    def __init__(self, session_id: str = None):
        self.session_id = session_id
        self.messages: List = []
    
    def add_user_message(self, content: str):
        """Add a user message to memory"""
        msg = HumanMessage(content=content)
        self.messages.append(msg)
    
    def add_ai_message(self, content: str):
        """Add an AI message to memory"""
        msg = AIMessage(content=content)
        self.messages.append(msg)
    
    def get_messages(self):
        """Get all messages"""
        return self.messages.copy()
    
    def clear(self):
        """Clear all messages"""
        self.messages = []
    
    def save_context(self, inputs: dict, outputs: dict):
        """Save conversation context (LangChain-compatible method)"""
        user_message = inputs.get("input", "")
        ai_message = outputs.get("output", "")
        
        if user_message:
            self.add_user_message(user_message)
        if ai_message:
            self.add_ai_message(ai_message)
    
    def load_memory_variables(self, inputs: dict = None):
        """Load memory variables (LangChain-compatible method)"""
        return {"chat_history": self.get_messages()}


# Storage for all conversation memories (in-memory)
conversation_memories: Dict[str, ConversationBufferMemory] = {}


# Pydantic models
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    use_memory: bool = True


class ChatResponse(BaseModel):
    response: str
    session_id: str
    timestamp: str
    tools_used: List[str] = []


# SSE Stream Reader for custom session-based protocol
class SSEStreamReader:
    """Custom stream reader for SSE connections with session endpoint"""
    def __init__(self, event_source):
        self.event_source = event_source
        self._queue = asyncio.Queue()
        self._task = None
        
    async def start(self):
        """Start reading from SSE stream"""
        self._task = asyncio.create_task(self._read_loop())
        
    async def _read_loop(self):
        """Background task to read SSE events"""
        try:
            async for event in self.event_source.aiter_sse():
                if event.data:
                    try:
                        # Parse JSON data from SSE event
                        data = json.loads(event.data)
                        await self._queue.put(data)
                    except json.JSONDecodeError:
                        # If not JSON, put raw data
                        await self._queue.put({"data": event.data, "event": event.event})
        except Exception as e:
            logger.error(f"Error in SSE read loop: {e}")
            await self._queue.put(None)  # Signal end
            
    def __aiter__(self):
        """Return async iterator"""
        return self
        
    async def __anext__(self):
        """Get next message"""
        data = await self._queue.get()
        if data is None:
            raise StopAsyncIteration
        return data
        
    async def __aenter__(self):
        """Enter async context"""
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context"""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


class SSEStreamWriter:
    """Custom stream writer for session-based endpoint"""
    def __init__(self, http_client, base_url, session_endpoint):
        self.http_client = http_client
        self.base_url = base_url
        self.session_endpoint = session_endpoint
        
    async def __aenter__(self):
        """Enter async context"""
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context"""
        pass
        
    async def send(self, message):
        """Send a message to the session endpoint"""
        try:
            # Extract the actual message content
            if hasattr(message, 'message'):
                actual_message = message.message
                if hasattr(actual_message, 'model_dump'):
                    data = actual_message.model_dump(exclude_none=True)
                elif hasattr(actual_message, 'dict'):
                    data = actual_message.dict(exclude_none=True)
                else:
                    data = actual_message
            elif hasattr(message, 'model_dump'):
                data = message.model_dump(exclude_none=True)
            elif hasattr(message, 'dict'):
                data = message.dict(exclude_none=True)
            else:
                data = message
            
            # Construct full URL
            url = f"{self.base_url}{self.session_endpoint}"
            
            # Send to session endpoint
            response = await self.http_client.post(
                url,
                json=data,
                headers={"Content-Type": "application/json"}
            )
            if response.status_code == 429:
                raise HTTPException(
                    status_code=429,
                    detail="LLM rate limit exceeded. Please wait and try again."
            )

            response.raise_for_status()

            
        except Exception as e:
            logger.error(f"Error writing to session endpoint: {e}", exc_info=True)


# MCP Client Manager with custom SSE handling
class MCPClientManager:
    def __init__(self):
        self.session: Optional[ClientSession] = None
        self.available_tools: List[Dict] = []
        self.http_client: Optional[httpx.AsyncClient] = None
        self.sse_url = MCP_SSE_URL
        self.session_endpoint = None
        self.base_url = None
        self.responses = {}  # Store responses by request ID
        self.sse_task = None  # Background SSE listener task
        self.request_id_counter = 3  # Start from 3 (1=initialize, 2=tools/list)
        
    async def connect(self):
        """Connect to MCP server via custom SSE"""
        try:
            logger.info(f"Connecting to MCP SSE endpoint: {self.sse_url}")
            
            # Parse base URL
            from urllib.parse import urlparse
            parsed = urlparse(self.sse_url)
            self.base_url = f"{parsed.scheme}://{parsed.netloc}"
            
            # Create HTTP client
            self.http_client = httpx.AsyncClient(timeout=300.0)
            
            # Start SSE connection in background
            self.sse_task = asyncio.create_task(self._sse_listener())
            
            # Wait for session endpoint (up to 5 seconds)
            for i in range(50):  # 50 * 0.1 = 5 seconds
                if self.session_endpoint:
                    break
                await asyncio.sleep(0.1)
            
            if not self.session_endpoint:
                raise Exception("Failed to get session endpoint from SSE after 5 seconds")
            
            logger.info(f"Session endpoint ready: {self.session_endpoint}")
            
            # Initialize MCP session
            await self._send_request({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "telinfy-host",
                        "version": "1.0.0"
                    }
                }
            })
            
            # Wait for initialize response
            init_response = await self._wait_for_response(1, timeout=10)
            if not init_response:
                raise Exception("No response to initialize")
            
            logger.info(f"Initialize successful: {init_response.get('result', {})}")
            
            # Get tools list
            await self._send_request({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {}
            })
            
            # Wait for tools response
            tools_response = await self._wait_for_response(2, timeout=10)
            if not tools_response:
                raise Exception("No response to tools/list")
            
            if "result" in tools_response and "tools" in tools_response["result"]:
                self.available_tools = [
                    {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "input_schema": tool.get("inputSchema", {})
                    }
                    for tool in tools_response["result"]["tools"]
                ]
                logger.info(f"Connected to MCP SSE server with {len(self.available_tools)} tools")
                return True
            
            logger.error(f"Failed to get tools from response: {tools_response}")
            return False
            
        except Exception as e:
            logger.error(f"Failed to connect to MCP SSE server: {e}", exc_info=True)
            return False
    
    async def _sse_listener(self):
        """Background task to listen for SSE events"""
        try:
            logger.info("Starting SSE listener...")
            async with httpx_sse.aconnect_sse(
                self.http_client,
                "GET",
                self.sse_url
            ) as event_source:
                logger.info("SSE connection established")
                async for event in event_source.aiter_sse():
                    logger.info(f"SSE Event: type='{event.event}', data='{event.data[:100] if event.data else None}'")
                    
                    # Handle endpoint event
                    if event.event == "endpoint":
                        self.session_endpoint = event.data.strip()
                        logger.info(f"✓ Got session endpoint: {self.session_endpoint}")
                    
                    # Handle message events (JSON-RPC responses)
                    elif event.data:
                        try:
                            data = json.loads(event.data)
                            
                            # Store response by ID
                            if "id" in data:
                                self.responses[data["id"]] = data
                                logger.info(f"✓ Stored response for request ID {data['id']}")
                            elif "method" in data:
                                logger.info(f"Received notification: {data['method']}")
                        except json.JSONDecodeError:
                            logger.debug(f"Non-JSON SSE data: {event.data}")
                    
        except Exception as e:
            logger.error(f"SSE listener error: {e}", exc_info=True)
    
    async def _send_request(self, request: dict):
        """Send a JSON-RPC request to the session endpoint"""
        if not self.session_endpoint:
            raise Exception("No session endpoint available")
        
        url = f"{self.base_url}{self.session_endpoint}"
        
        logger.info(f"→ Sending request ID {request.get('id')}: {request.get('method')}")
        
        response = await self.http_client.post(
            url,
            json=request,
            headers={"Content-Type": "application/json"}
        )
        
        logger.info(f"← POST response: {response.status_code} {response.reason_phrase}")
        
        # 202 Accepted means response will come via SSE
        if response.status_code not in [200, 202]:
            raise Exception(f"Unexpected status code: {response.status_code}")
    
    async def _wait_for_response(self, request_id: int, timeout: float = 10):
        """Wait for a response with the given ID"""
        logger.info(f"⏳ Waiting for response to request ID {request_id} (timeout: {timeout}s)")
        start_time = asyncio.get_event_loop().time()
        
        while (asyncio.get_event_loop().time() - start_time) < timeout:
            if request_id in self.responses:
                response = self.responses.pop(request_id)
                logger.info(f"✓ Got response for request ID {request_id}")
                return response
            await asyncio.sleep(0.1)
        
        logger.error(f" Timeout waiting for response to request {request_id}")
        return None
    
    async def call_tool(self, tool_name: str, arguments: Dict) -> str:
        """Call a tool via the session endpoint"""
        if not self.session_endpoint:
            raise Exception("Not connected to MCP server")
        
        try:
            # Get next request ID
            request_id = self.request_id_counter
            self.request_id_counter += 1
            
            # Send request
            await self._send_request({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": arguments
                }
            })
            
            # Wait for response
            response = await self._wait_for_response(request_id, timeout=30)
            
            if not response:
                return f"Error: Timeout waiting for response to {tool_name}"
            
            if "error" in response:
                error_detail = response['error']
                logger.error(f"Tool call error for {tool_name}: {error_detail}")
                return f"Error: {error_detail.get('message', error_detail)}"
            
            if "result" in response and "content" in response["result"]:
                content = response["result"]["content"]
                if isinstance(content, list) and len(content) > 0:
                    text_content = content[0].get("text", "No response")
                    
                    # Smart handling for large responses
                    if len(text_content) > 15000:
                        logger.warning(f"Large response from {tool_name} ({len(text_content)} chars), attempting to summarize")
                        
                        # Special handling for whatsapp_campaign
                        if tool_name == "whatsapp_campaign":
                            try:
                                # Parse the JSON response
                                data = json.loads(text_content)
                                
                                if "campaigns" in data and isinstance(data["campaigns"], list):
                                    campaigns = data["campaigns"]
                                    total = len(campaigns)
                                    
                                    # Create a summary with essential info from all campaigns
                                    summary = {
                                        "success": data.get("success", True),
                                        "total_campaigns": total,
                                        "campaigns": []
                                    }
                                    
                                    # Include essential fields from each campaign (remove large wa_data)
                                    for campaign in campaigns:
                                        summary["campaigns"].append({
                                            "tid": campaign.get("tid"),
                                            "campaign_name": campaign.get("campaign_name"),
                                            "template_name": campaign.get("template_name"),
                                            "no_of_wa": campaign.get("no_of_wa"),
                                            "sent_wa": campaign.get("sent_wa"),
                                            "delivered_wa": campaign.get("delivered_wa"),
                                            "read_wa": campaign.get("read_wa"),
                                            "un_delivered_wa": campaign.get("un_delivered_wa"),
                                            "recv_timestamp": campaign.get("recv_timestamp"),
                                            "status1": campaign.get("status1")
                                            # Omitting wa_data which contains the huge template JSON
                                        })
                                    
                                    text_content = json.dumps(summary, indent=2)
                                    logger.info(f"Summarized {total} WhatsApp campaigns (reduced from {len(text_content)} to {len(json.dumps(summary))} chars)")
                                
                            except json.JSONDecodeError:
                                logger.warning("Could not parse whatsapp_campaign response as JSON, truncating instead")
                                text_content = text_content[:10000] + "\n\n[Response truncated due to length]"
                        
                        else:
                            # For other large responses, just truncate
                            text_content = text_content[:10000] + "\n\n[Response truncated due to length]"
                    
                    return text_content
                return str(content)
            
            return json.dumps(response)
            
        except Exception as e:
            logger.error(f"Error calling tool {tool_name}: {e}", exc_info=True)
            return f"Error: {str(e)}"
    
    async def disconnect(self):
        """Disconnect from MCP server"""
        try:
            # Cancel SSE listener task
            if self.sse_task:
                self.sse_task.cancel()
                try:
                    await self.sse_task
                except asyncio.CancelledError:
                    pass
            
            if self.http_client:
                await self.http_client.aclose()
            
            logger.info("Disconnected from MCP SSE server")
        except Exception as e:
            logger.error(f"Error during disconnect: {e}")


# Initialize clients globally (will be set in lifespan)
mcp_client = None
cerebras_client = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown"""
    global mcp_client, cerebras_client
    
    # Startup
    logger.info("Starting up MCP Host application with custom SSE connection...")
    mcp_client = MCPClientManager()
    cerebras_client = CerebrasClient(CEREBRAS_API_KEY)
    
    success = await mcp_client.connect()
    if not success:
        logger.error("Failed to connect to MCP SSE server on startup")
    
    yield
    
    # Shutdown
    logger.info("Shutting down MCP Host application...")
    if mcp_client:
        await mcp_client.disconnect()
    if cerebras_client:
        await cerebras_client.close()

# FastAPI app with lifespan
app = FastAPI(
    title="Telinfy MCP Host with Custom SSE Connection",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


# Memory Manager
def get_or_create_memory(session_id: str) -> ConversationBufferMemory:
    """Get or create LangChain-style conversation memory for a session"""
    if session_id not in conversation_memories:
        conversation_memories[session_id] = ConversationBufferMemory(session_id=session_id)
        logger.info(f"Created in-memory storage for session {session_id}")
    
    return conversation_memories[session_id]


# Cerebras LLM Client
class CerebrasClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = httpx.AsyncClient(timeout=60.0)
    
    async def generate_response(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict:
        """Generate response from Cerebras API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": CEREBRAS_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        
        try:
            response = await self.client.post(
                CEREBRAS_API_URL,
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            return response.json()
            
        except httpx.HTTPError as e:
            logger.error(f"Cerebras API error: {e}")
            raise HTTPException(status_code=500, detail=f"LLM API error: {str(e)}")
    
    async def close(self):
        await self.client.aclose()
SYSTEM_PROMPT = """You are a helpful AI assistant with access to Telinfy messaging services, only answer querires related to this server. 
You can help users send SMS, WhatsApp messages, manage phonebooks, schedule campaigns, and fetch reports.

When a user asks about Telinfy services:
1. First, ensure they are logged in (use login_to_telinfy if needed)
2. Use the appropriate tools to fulfill their request
3. Provide clear, helpful responses about the results

Available capabilities:
- Authentication: Login to Telinfy
- SMS: Send, schedule, and manage SMS campaigns
- WhatsApp: Send WhatsApp campaigns,fetch reports and list whatsapp campaigns available 
- Phonebook: Create groups, manage contacts
- Reports: Fetch SMS, RCS, and WhatsApp reports

Always be helpful, clear, and accurate in your responses. When using tools, explain what you're doing."""


def convert_tools_to_openai_format(mcp_tools: List[Dict]) -> List[Dict]:
    """Convert MCP tool definitions to OpenAI function calling format"""
    openai_tools = []
    for tool in mcp_tools:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"]
            }
        })
    return openai_tools


async def process_chat(
    user_message: str,
    session_id: str,
    use_memory: bool = True
) -> ChatResponse:
    """Process chat message with LLM and tool calling using LangChain-style memory"""
    
    # Get or create memory
    memory = None
    if use_memory:
        memory = get_or_create_memory(session_id)
    
    # Build message history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Add LangChain memory context if available
    if memory:
        history = memory.load_memory_variables({})
        chat_history = history.get("chat_history", [])
        for msg in chat_history:
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
    
    # Add current user message
    messages.append({"role": "user", "content": user_message})
    
    # Convert MCP tools to OpenAI format
    tools = convert_tools_to_openai_format(mcp_client.available_tools)
    
    tools_used = []
    max_iterations = 5
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        
        # Get LLM response
        llm_response = await cerebras_client.generate_response(
            messages=messages,
            tools=tools
        )
        
        assistant_message = llm_response["choices"][0]["message"]
        
        # Check if LLM wants to call tools
        if assistant_message.get("tool_calls"):
            messages.append(assistant_message)
            
            for tool_call in assistant_message["tool_calls"]:
                function_name = tool_call["function"]["name"]
                function_args = json.loads(tool_call["function"]["arguments"])
                
                logger.info(f"Calling tool: {function_name}")
                tools_used.append(function_name)
                
                # Execute tool via MCP
                tool_result = await mcp_client.call_tool(function_name, function_args)
                
                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "name": function_name,
                    "content": tool_result
                })
        else:
            # No more tool calls, final response
            final_response = assistant_message["content"]
            
            # Save to LangChain-style memory
            if memory:
                memory.save_context(
                    {"input": user_message},
                    {"output": final_response}
                )
                logger.info(f"Saved conversation to in-memory storage for session {session_id}")
            
            return ChatResponse(
                response=final_response,
                session_id=session_id,
                timestamp=datetime.now().isoformat(),
                tools_used=tools_used
            )
    
    return ChatResponse(
        response="I apologize, but I couldn't complete your request after multiple attempts.",
        session_id=session_id,
        timestamp=datetime.now().isoformat(),
        tools_used=tools_used
    )


# API Routes
@app.get("/debug/tool/{tool_name}")
async def debug_tool(tool_name: str):
    """Debug endpoint to test tool calls directly"""
    try:
        logger.info(f"DEBUG: Testing tool {tool_name}")
        
        # Get request ID
        request_id = mcp_client.request_id_counter
        mcp_client.request_id_counter += 1
        
        # Build request - empty arguments for parameter-less tools
        request_payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": {}
            }
        }
        
        logger.info(f"DEBUG: Sending request: {json.dumps(request_payload, indent=2)}")
        
        # Send request
        await mcp_client._send_request(request_payload)
        
        # Wait for response with extended timeout
        response = await mcp_client._wait_for_response(request_id, timeout=30)
        
        logger.info(f"DEBUG: Received response: {json.dumps(response, indent=2) if response else 'None'}")
        
        return {
            "request": request_payload,
            "response": response,
            "success": "error" not in response if response else False
        }
        
    except Exception as e:
        logger.error(f"DEBUG: Error testing tool: {e}", exc_info=True)
        import traceback
        return {
            "error": str(e),
            "traceback": traceback.format_exc()
        }
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "mcp_connected": mcp_client.session_endpoint is not None if mcp_client else False,
        "mcp_connection_type": "Custom SSE",
        "mcp_endpoint": MCP_SSE_URL,
        "session_endpoint": mcp_client.session_endpoint if mcp_client else None,
        "available_tools": len(mcp_client.available_tools) if mcp_client else 0,
        "active_sessions": len(conversation_memories),
        "memory_type": "LangChain-style ConversationBufferMemory (In-Memory)"
    }


@app.get("/status")
async def status():
    """Status endpoint for frontend"""
    return {
        "mcp_connected": mcp_client.session_endpoint is not None if mcp_client else False,
        "connection_type": "Custom SSE",
        "endpoint": MCP_SSE_URL
    }


@app.get("/tools")
async def list_tools():
    """List all available MCP tools"""
    return {"tools": mcp_client.available_tools if mcp_client else []}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint"""
    try:
        response = await process_chat(
            user_message=request.message,
            session_id=request.session_id,
            use_memory=request.use_memory
        )
        return response
    except Exception as e:
        logger.error(f"Error processing chat: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memory/{session_id}")
async def clear_memory(session_id: str):
    """Clear LangChain-style conversation memory for a session"""
    if session_id in conversation_memories:
        del conversation_memories[session_id]
        logger.info(f"Cleared in-memory storage for session {session_id}")
        return {"message": f"Memory cleared for session {session_id}"}
    return {"message": f"No memory found for session {session_id}"}


@app.get("/memory/{session_id}")
async def get_memory(session_id: str):
    """Get LangChain-style conversation history for a session"""
    if session_id in conversation_memories:
        memory = conversation_memories[session_id]
        history = memory.load_memory_variables({})
        
        # Convert to serializable format
        messages = []
        for msg in history.get("chat_history", []):
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
        
        return {
            "session_id": session_id,
            "messages": messages,
            "memory_type": "LangChain-style (In-Memory)"
        }
    return {"session_id": session_id, "messages": [], "memory_type": "LangChain-style (In-Memory)"}


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time chat"""
    await websocket.accept()
    logger.info(f"WebSocket connection established for session {session_id}")
    
    try:
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            response = await process_chat(
                user_message=message_data.get("message", ""),
                session_id=session_id,
                use_memory=message_data.get("use_memory", True)
            )
            
            await websocket.send_json(response.dict())
            
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for session {session_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        await websocket.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 3000)),
        log_level="info"
    )
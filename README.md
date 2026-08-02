# Telinfy MCP Project

An AI-powered chatbot for the **Telinfy messaging platform** built using the **Model Context Protocol (MCP)**. The project enables users to perform Telinfy business operations such as sending SMS, creating WhatsApp campaigns, managing phonebooks, scheduling campaigns, and fetching reports through natural language conversations.

---

## Overview

The Telinfy MCP Project combines a Large Language Model (LLM) with the Model Context Protocol (MCP) to provide an intelligent conversational interface for Telinfy's messaging services.

Instead of manually navigating dashboards or calling APIs, users can simply describe what they want in natural language. The LLM determines whether a business operation is required and automatically invokes the appropriate MCP tool to complete the request.

---

## Features

- Natural language interaction with the Telinfy platform
- AI-powered function/tool calling using MCP
- Conversation memory for contextual responses
- SMS management
- WhatsApp campaign management
- Phonebook management
- Campaign scheduling
- Report retrieval
- Session-based authentication
- Modular MCP tool architecture

---

---

## Workflow

1. The user submits a request through the chat interface.
2. The FastAPI MCP Host maintains conversation history and prepares the prompt.
3. Available MCP tools are provided to the Cerebras GPT-OSS model.
4. If a business action is required, the model generates a tool call.
5. The Host communicates with the MCP Server using **Server-Sent Events (SSE)** and **JSON-RPC**.
6. The MCP Server authenticates the request and executes the appropriate Telinfy API.
7. The API response is returned to the Host.
8. The Host forwards the result to the LLM, which generates a natural-language response for the user.

---

## Technologies Used

- Python
- FastAPI
- Model Context Protocol (MCP)
- Cerebras GPT-OSS 120B 
- Server-Sent Events (SSE)
- JSON-RPC
- JWT Authentication

---


## Example Queries

```
Send an SMS to "phone number" with message "message" using template id "template id" and sender id "sender id".

show me all scheduled sms campaigns.

Show my latest SMS reports.

List all phonebook groups

List all active campaigns.
```

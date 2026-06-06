"use client";

import React, { useState, useEffect, useRef } from "react";
import { 
  MessageSquare, 
  PanelLeftClose, 
  PanelLeft, 
  Plus, 
  SendHorizontal, 
  Wand, 
  User, 
  Bot,
  Settings,
  Atom
} from "lucide-react";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  isError?: boolean;
}

export default function ChatInterface() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isLoading, setIsLoading] = useState(false); // Track backend pending requests
  
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;

    const userPrompt = input.trim();
    const userMessage: Message = {
      id: Date.now().toString(),
      role: "user",
      content: userPrompt,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);

    try {
      // Connects directly to your local FastAPI backend instance
      const response = await fetch("http://127.0.0.1:8000/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prompt: userPrompt,
          temperature: 0.8, // Tailored to align with your app.py configuration parameters
        }),
      });

      if (!response.ok) {
        throw new Error(`Server returned status: ${response.status}`);
      }

      const data = await response.json();

      // Check if backend returned an internal model processing error
      if (data.error) {
        throw new Error(data.error);
      }

      const assistantMessage: Message = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: data.response,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error: any) {
      // Display a beautiful error block inline within the chat stream
      const errorMessage: Message = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: `Error connecting to Narrative Studio Server: ${error.message || "Failed to fetch response."}. Ensure your backend app.py server is running at port 8000.`,
        isError: true
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const startNewChat = () => {
    setMessages([]);
  };

  return (
    <div className="relative flex h-screen w-screen overflow-hidden bg-[#0b0813] text-gray-100 font-sans">
      
      {/* --- GEMINI-STYLE AMBIENT GLOWS --- */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none z-0">
        <div className="absolute top-1/4 left-1/3 w-[500px] h-[500px] bg-purple-600/10 rounded-full blur-[120px] animate-fluid-bg mix-blend-screen" />
        <div className="absolute bottom-1/4 right-1/4 w-[600px] h-[600px] bg-emerald-800/10 rounded-full blur-[150px] animate-fluid-bg mix-blend-screen" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[400px] h-[400px] bg-gradient-to-tr from-purple-500/5 to-emerald-500/5 rounded-full blur-[100px]" />
      </div>

      {/* --- SIDEBAR --- */}
      <aside 
        className={`fixed inset-y-0 left-0 z-20 flex flex-col bg-[#13101f]/80 backdrop-blur-xl border-r border-purple-950/40 transition-all duration-300 ease-in-out
          ${isSidebarOpen ? "w-64 translate-x-0" : "w-0 -translate-x-full"} md:relative md:translate-x-0`}
        style={{ width: isSidebarOpen ? "16rem" : "0rem", minWidth: isSidebarOpen ? "16rem" : "0rem" }}
      >
        {isSidebarOpen && (
          <div className="flex flex-col h-full p-3">
            <div className="flex items-center justify-between mb-4">
              <button 
                onClick={startNewChat}
                className="flex items-center gap-2 px-3 py-2.5 text-sm font-medium text-purple-200 bg-purple-950/40 hover:bg-purple-900/40 border border-purple-800/30 rounded-lg transition-all w-[80%]"
              >
                <Plus size={16} />
                New Chat
              </button>
              <button 
                onClick={() => setIsSidebarOpen(false)} 
                className="p-2 hover:bg-purple-950/50 rounded-lg text-gray-400 hover:text-gray-200 hidden md:block"
              >
                <PanelLeftClose size={18} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto space-y-1 pr-1">
              <p className="text-xs font-semibold text-purple-400/60 px-2 mb-2 tracking-wider uppercase">Recent</p>
              {[messages[0]?.content || "New Chat"].map((chat, index) => (
                <button 
                  key={index} 
                  className={`flex items-center gap-3 w-full px-3 py-2 text-sm text-left rounded-lg transition-colors truncate
                    ${index === 0 ? "bg-purple-950/30 text-purple-200 border border-purple-900/20" : "text-gray-400 hover:bg-purple-950/20 hover:text-gray-200"}`}
                >
                  <MessageSquare size={15} className="shrink-0 text-purple-400/70" />
                  <span className="truncate">{chat}</span>
                </button>
              ))}
            </div>

            <div className="border-t border-purple-950/60 pt-2 mt-auto">
              <button className="flex items-center gap-3 w-full px-3 py-2.5 text-sm text-gray-400 hover:bg-purple-950/30 hover:text-gray-200 rounded-lg transition-colors">
                <Settings size={16} />
                Settings
              </button>
            </div>
          </div>
        )}
      </aside>

      {/* --- MAIN CHAT AREA --- */}
      <main className="relative flex-1 flex flex-col h-full z-10 overflow-hidden">
        
        <header className="flex items-center justify-between px-4 py-3 border-b border-purple-950/20 bg-[#0b0813]/40 backdrop-blur-md">
          <div className="flex items-center gap-3">
            {!isSidebarOpen && (
              <button 
                onClick={() => setIsSidebarOpen(true)} 
                className="p-2 hover:bg-purple-950/40 rounded-lg text-gray-400 hover:text-gray-200 transition-colors"
              >
                <PanelLeft size={20} />
              </button>
            )}
            <div className="flex items-center gap-2 font-semibold text-lg bg-gradient-to-r from-purple-400 to-indigo-300 bg-clip-text text-transparent">
              <Atom size={25} className="text-purple-400 animate-pulse" />
              Astral-V1.0-123M
            </div>
          </div>
        </header>

        {/* Scrollable Conversation Thread */}
        <div className="flex-1 overflow-y-auto px-4 py-6 scrollbar-thin scrollbar-thumb-purple-950">
          <div className="max-w-3xl mx-auto min-h-full flex flex-col">
            {messages.length === 0 ? (
              /* GEMINI-STYLE HERO GREETING */
              <div className="flex-1 flex flex-col items-center justify-center text-center py-12">
                <h1 className="text-4xl md:text-5xl font-semibold bg-gradient-to-r from-purple-400 via-indigo-300 to-purple-400 bg-clip-text text-transparent mb-4 tracking-tight">
                  How can I help you today?
                </h1>
                <p className="text-gray-400 text-sm max-w-sm">
                  Connected to <span className="font-semibold bg-gradient-to-r from-purple-400 via-indigo-300 to-purple-400 bg-clip-text text-transparent mb-4 tracking-tight">Astral</span> Narrative Engine. Ask me to generate a story, solve a problem, or rewrite text.
                </p>
              </div>
            ) : (
              <div className="space-y-6">
                {messages.map((msg) => (
                  <div 
                    key={msg.id} 
                    className={`flex gap-4 p-4 rounded-2xl transition-all ${
                      msg.role === "user" 
                        ? "bg-purple-950/20 border border-purple-900/10 backdrop-blur-sm ml-12" 
                        : msg.isError 
                          ? "bg-red-950/20 border border-red-900/30 mr-12 text-red-300"
                          : "bg-transparent mr-12"
                    }`}
                  >
                    <div className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 shadow-inner ${
                      msg.role === "user" 
                        ? "bg-purple-800 text-purple-100" 
                        : msg.isError
                          ? "bg-red-900 text-red-100"
                          : "bg-gradient-to-tr from-purple-600 to-indigo-600 text-white"
                    }`}>
                      {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
                    </div>

                    <div className="flex-1 space-y-1 pt-0.5">
                      <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">
                        {msg.role === "user" ? "You" : msg.isError ? "System Alert" : "StoryGPT Engine"}
                      </p>
                      <p className={`text-[15px] leading-relaxed whitespace-pre-wrap ${msg.isError ? "text-red-200" : "text-gray-200"}`}>
                        {msg.content}
                      </p>
                    </div>
                  </div>
                ))}

                {/* Premium Generation Loading State */}
                {isLoading && (
                  <div className="flex gap-4 p-4 rounded-2xl bg-transparent mr-12 animate-pulse">
                    <div className="w-8 h-8 rounded-lg flex items-center justify-center shrink-0 bg-purple-950 text-purple-400">
                      <Atom size={16} className="animate-pulse" />
                    </div>
                    <div className="flex-1 space-y-2 pt-1.5">
                      <div className="h-3 bg-purple-950/60 rounded w-24"></div>
                      <div className="space-y-1.5">
                        <div className="h-3 bg-purple-950/40 rounded w-full"></div>
                        <div className="h-3 bg-purple-950/40 rounded w-5/6"></div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
            
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Input Form Footer */}
        <footer className="p-4 bg-gradient-to-t from-[#0b0813] via-[#0b0813]/90 to-transparent">
          <form onSubmit={handleSend} className="max-w-3xl mx-auto relative">
            <div className="relative flex items-center bg-[#161224]/90 border border-purple-900/40 rounded-2xl p-1 focus-within:border-purple-600 focus-within:ring-2 focus-within:ring-purple-900/50 transition-all shadow-2xl backdrop-blur-md">
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSend(e);
                  }
                }}
                placeholder={isLoading ? "Generating story path..." : "Ask me anything..."}
                disabled={isLoading}
                rows={1}
                className="flex-1 bg-transparent py-3 px-4 text-gray-200 placeholder-gray-500 focus:outline-none resize-none max-h-32 text-sm disabled:cursor-not-allowed"
              />
              <button
                type="submit"
                disabled={!input.trim() || isLoading}
                className={`p-2.5 rounded-xl mr-1 transition-all ${
                  input.trim() && !isLoading
                    ? "bg-gradient-to-r from-purple-600 to-indigo-600 text-white hover:opacity-90 shadow-md" 
                    : "text-gray-600 bg-transparent cursor-not-allowed"
                }`}
              >
                <SendHorizontal size={18} />
              </button>
            </div>
            <p className="text-center text-[11px] text-gray-500 mt-2">
              Connected to ForGen Native Studio Back-end. Tokens process in real-time.
            </p>
          </form>
        </footer>
      </main>
    </div>
  );
}
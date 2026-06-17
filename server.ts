import express from "express";
import path from "path";
import dotenv from "dotenv";
import fs from "fs";
import { GoogleGenAI, Type } from "@google/genai";
import { createServer as createViteServer } from "vite";

dotenv.config();

// Lazy initialization of GoogleGenAI client to prevent crashing on boot if key is missing as per guidelines
let aiInstance: GoogleGenAI | null = null;
function getGeminiClient(): GoogleGenAI {
  if (!aiInstance) {
    const key = process.env.GEMINI_API_KEY;
    if (!key) {
      throw new Error("GEMINI_API_KEY environment variable is not defined. Please configure it in your Secrets.");
    }
    aiInstance = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiInstance;
}

interface RetryOptions {
  retries?: number;
  delay?: number;
}

// Resilient API calling wrapper with exponential backoff for transient statuses like 503 overlays
async function withRetry<T>(fn: () => Promise<T>, options: RetryOptions = {}): Promise<T> {
  const retries = options.retries ?? 3;
  let delay = options.delay ?? 1500;
  
  for (let i = 0; i < retries; i++) {
    try {
      return await fn();
    } catch (err: any) {
      const statusValue = err?.status ?? err?.statusCode ?? 0;
      const isTransient = 
        statusValue === 503 || 
        statusValue === 429 || 
        statusValue === 500 ||
        (err.message && (
          err.message.includes("503") || 
          err.message.includes("temporary") || 
          err.message.includes("demand") || 
          err.message.includes("overloaded") ||
          err.message.includes("UNAVAILABLE") ||
          err.message.includes("rate limit")
        ));
      
      if (isTransient && i < retries - 1) {
        console.warn(`Transient API error active (${err.message || err}). Automating retry in ${delay}ms (attempt ${i + 1}/${retries})...`);
        await new Promise((resolve) => setTimeout(resolve, delay));
        delay *= 2;
      } else {
        throw err;
      }
    }
  }
  throw new Error("Transmitting request failed after maximum retry attempts due to temporary model high demand.");
}

// JSON Schemas for Gemini response validation
const AnalysisSchema = {
  type: Type.OBJECT,
  properties: {
    summary: {
      type: Type.STRING,
      description: "Summary of 2 to 3 sentences in simple language.",
    },
    type: {
      type: Type.STRING,
      description: "The type of the contract (e.g. Lease, Service Agreement, Buy and Sell, Employment).",
    },
    parties: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "The parties identified in the contract.",
    },
    problematic_clauses: {
      type: Type.ARRAY,
      description: "List of problematic, abusive, or unbalanced clauses found.",
      items: {
        type: Type.OBJECT,
        properties: {
          title: { type: Type.STRING, description: "Short name of the problem found in this clause." },
          excerpt: { type: Type.STRING, description: "Exact excerpt of the contract that illustrates the problem (max 120 characters)." },
          risk: { type: Type.STRING, description: "Clear explanation of the legal risk this excerpt represents." },
          suggestion: { type: Type.STRING, description: "Suggested alternative wording or how to mitigate the risk." },
          severity: { 
            type: Type.STRING, 
            description: "Severity of the pointed issue (high, medium, or low).",
            enum: ["high", "medium", "low"] 
          },
          // --- New Financial Impact Layer ---
          financial_impact_level: {
            type: Type.STRING,
            description: "Estimated financial risk severity level.",
            enum: ["high", "medium", "low"]
          },
          financial_impact_estimate: {
            type: Type.STRING,
            description: "Estimate of potential cost or penalty percentage/amount (e.g., 'May generate costs equivalent to 15% of the contract value' or direct potential cost)."
          },
          probability: {
            type: Type.STRING,
            description: "Probability of the risk turning into an actual fine/loss.",
            enum: ["high", "medium", "low"]
          },
          explanation_reason: {
            type: Type.STRING,
            description: "A detailed reason why this clause represents a risk under legal balance standards."
          },
          // --- New Negotiation Helper ---
          suggested_negotiation_wording: {
            type: Type.STRING,
            description: "An optimized, legally sound and fair alternative clause text drafted on behalf of the customer."
          },
          message_to_the_other_party: {
            type: Type.STRING,
            description: "A highly polite, professional negotiation email/message proposal ready to send to the opposing party to request adjusting this clause."
          },
          negotiation_justification: {
            type: Type.STRING,
            description: "Strong business/legal justification arguments to support requesting this adjustment."
          },
          // --- Trust & Transparency ---
          confidence_score: {
            type: Type.INTEGER,
            description: "AI confidence level in this judgment from 0 to 100."
          },
          pattern_identified: {
            type: Type.STRING,
            description: "Name of the system legal pattern matched (e.g. Unbalanced Fine, Arbitrary Termination, Broad Intellectual Property Waiver)."
          },
          reasons_checked: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: "List of reasons/checks identified (e.g., ['unilateral obligation', 'undefined term', 'absence of termination notice'])."
          }
        },
        required: [
          "title", "excerpt", "risk", "suggestion", "severity",
          "financial_impact_level", "financial_impact_estimate", "probability", "explanation_reason",
          "suggested_negotiation_wording", "message_to_the_other_party", "negotiation_justification",
          "confidence_score", "pattern_identified", "reasons_checked"
        ]
      }
    },
    missing_clauses: {
      type: Type.ARRAY,
      description: "Fundamental clauses that are missing in the contract and should be inserted for safety.",
      items: {
        type: Type.OBJECT,
        properties: {
          title: { type: Type.STRING, description: "Name of the missing clause." },
          reason: { type: Type.STRING, description: "Reason or justification of why to add it." }
        },
        required: ["title", "reason"]
      }
    },
    positive_points: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "Positive, fair, or well-protected points of the contract.",
    },
    risk_level: {
      type: Type.STRING,
      description: "Overall risk level evaluated in the contract.",
      enum: ["low", "medium", "high"]
    },
    score: {
      type: Type.INTEGER,
      description: "Overall security score of the contract, ranging from 0 (extremely risky) to 100 (very safe)."
    },
    // --- New Health Score Breakdown ---
    health_breakdown: {
      type: Type.OBJECT,
      description: "Sub-metrics of contract health score (0-100 values to evaluate protection, balance, clarity, and financial risk).",
      properties: {
        protection: { type: Type.INTEGER },
        balance: { type: Type.INTEGER },
        clarity: { type: Type.INTEGER },
        financial_risk: { type: Type.INTEGER }
      },
      required: ["protection", "balance", "clarity", "financial_risk"]
    },
    // --- New Full Length Improved Version ---
    improved_contract_text: {
      type: Type.STRING,
      description: "A complete, fully optimized and restructured draft of the entire contract text, curing and editing all problematic items, adding missing safe harbor clauses, maintaining original intent and professional legal language."
    }
  },
  required: [
    "summary", "type", "parties", "problematic_clauses", 
    "missing_clauses", "positive_points", "risk_level", "score",
    "health_breakdown", "improved_contract_text"
  ]
};

const ComparisonSchema = {
  type: Type.OBJECT,
  properties: {
    summary_a: { type: Type.STRING, description: "Slipped description of contract A." },
    summary_b: { type: Type.STRING, description: "Slipped description of contract B." },
    score_a: { type: Type.INTEGER, description: "Overall safety score of contract A (0-100)." },
    score_b: { type: Type.INTEGER, description: "Overall safety score of contract B (0-100)." },
    risk_level_a: { type: Type.STRING, enum: ["low", "medium", "high"], description: "Risk level of contract A." },
    risk_level_b: { type: Type.STRING, enum: ["low", "medium", "high"], description: "Risk level of contract B." },
    advantages_a: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "List of specific advantages of Contract A over B."
    },
    advantages_b: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "List of specific advantages of Contract B over A."
    },
    differences: {
      type: Type.ARRAY,
      description: "Point-by-point comparison of key specific topics (penalties, termination, terms, limits).",
      items: {
        type: Type.OBJECT,
        properties: {
          aspect: { type: Type.STRING, description: "Analyzed legal aspect (e.g. Fine, Forum, Exclusivity)." },
          contract_a: { type: Type.STRING, description: "How the aspect is treated in contract A." },
          contract_b: { type: Type.STRING, description: "How the aspect is treated in contract B." },
          better: { type: Type.STRING, enum: ["A", "B", "tie"], description: "Which contract has a more favorable wording or clause." }
        },
        required: ["aspect", "contract_a", "contract_b", "better"]
      }
    },
    recommendation: {
      type: Type.STRING,
      description: "Qualified recommendation on which contract to sign and the objective reasons."
    }
  },
  required: [
    "summary_a", "summary_b", "score_a", "score_b", "risk_level_a", "risk_level_b",
    "advantages_a", "advantages_b", "differences", "recommendation"
  ]
};

// ==========================================
// PERSISTENT DATABASE ENGINE (JSON-STORE)
// ==========================================

interface UserProfile {
  id: string; // lowercase email
  email: string;
  name: string;
  plan: "free" | "essential" | "business" | "enterprise";
  subscription_status: string;
  monthly_reviews_used: number;
  monthly_limit: number;
  reset_date: string;
}

interface ContractRecord {
  id: string;
  user_id: string;
  filename: string;
  text: string;
  created_at: string;
}

interface AnalysisRecord {
  contract_id: string;
  risk_score: number;
  findings: any;
  recommendations: string;
  created_at: string;
}

interface SubscriptionRecord {
  user_id: string;
  paypal_subscription_id: string;
  plan: "free" | "essential" | "business" | "enterprise";
  status: string;
  renewal_date: string;
}

interface DatabaseSchema {
  users: Record<string, UserProfile>;
  contracts: Record<string, ContractRecord>;
  analyses: Record<string, AnalysisRecord>;
  subscriptions: Record<string, SubscriptionRecord>;
}

const DB_FILE = path.join(process.cwd(), "db.json");

function readDB(): DatabaseSchema {
  try {
    if (!fs.existsSync(DB_FILE)) {
      const defaultData: DatabaseSchema = { 
        users: {}, 
        contracts: {}, 
        analyses: {}, 
        subscriptions: {} 
      };
      fs.writeFileSync(DB_FILE, JSON.stringify(defaultData, null, 2), "utf8");
      return defaultData;
    }
    const content = fs.readFileSync(DB_FILE, "utf8");
    const parsed = JSON.parse(content);
    if (!parsed.users) parsed.users = {};
    if (!parsed.contracts) parsed.contracts = {};
    if (!parsed.analyses) parsed.analyses = {};
    if (!parsed.subscriptions) parsed.subscriptions = {};
    return parsed;
  } catch (err) {
    console.error("Error reading db.json, replacing with empty database schema", err);
    return { users: {}, contracts: {}, analyses: {}, subscriptions: {} };
  }
}

function writeDB(data: DatabaseSchema) {
  try {
    fs.writeFileSync(DB_FILE, JSON.stringify(data, null, 2), "utf8");
  } catch (err) {
    console.error("Critical error saving to db.json database file", err);
  }
}

const LIMITS_BY_PLAN = {
  free: 2,
  essential: 15,
  business: 75,
  enterprise: 9999
};

const PAYPAL_PLAN_MAP: Record<string, "free" | "essential" | "business" | "enterprise"> = {
  "P-4JH84073D7016335UNIY5NDQ": "enterprise",
  "P-8XL87571KF864234SNIY5QBQ": "business",
  "P-8UN77802TN145662CNIY5Q6Q": "essential"
};

function getOrCreateUser(db: DatabaseSchema, email: string): UserProfile {
  const normEmail = email.trim().toLowerCase();
  
  if (!db.users[normEmail]) {
    const namePart = normEmail.split("@")[0];
    const capitalizedName = namePart.charAt(0).toUpperCase() + namePart.slice(1);

    db.users[normEmail] = {
      id: normEmail,
      email: normEmail,
      name: capitalizedName,
      plan: "free",
      subscription_status: "ACTIVE",
      monthly_reviews_used: 0,
      monthly_limit: 2,
      reset_date: new Date(Date.now() + 30 * 24 * 60 * 60 * 1000).toISOString().split("T")[0],
    };
    writeDB(db);
  }

  const user = db.users[normEmail];

  // Auto Reset checks: check if next reset_date has arrived to refresh the review limits
  const todayStr = new Date().toISOString().split("T")[0];
  if (user.reset_date && todayStr >= user.reset_date) {
    user.monthly_reviews_used = 0;
    user.reset_date = new Date(Date.now() + 30 * 24 * 60 * 60 * 1000).toISOString().split("T")[0];
    writeDB(db);
  }

  return user;
}

function checkAndIncrementUsage(email: string): { allowed: boolean; user: UserProfile } {
  const db = readDB();
  const user = getOrCreateUser(db, email);

  if (user.monthly_reviews_used >= user.monthly_limit) {
    return { allowed: false, user };
  }

  user.monthly_reviews_used += 1;
  writeDB(db);
  
  return { allowed: true, user };
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: "15mb" }));

  // API - Get current user active status
  app.get("/api/user-status", (req, res) => {
    try {
      const email = (req.query.email as string) || "sollyon.contact@gmail.com";
      const db = readDB();
      const user = getOrCreateUser(db, email);
      return res.json({ user });
    } catch (err: any) {
      console.error("Error fetching user status:", err);
      return res.status(500).json({ error: err.message });
    }
  });

  // API - Register PayPal Subscription after client approval
  app.post("/api/paypal/subscribe", (req, res) => {
    try {
      const { email, subscriptionId, paypalPlanId, planName, status, nextBillingDate } = req.body;
      if (!email) {
        return res.status(400).json({ error: "User email is required for activating subscription." });
      }

      const db = readDB();
      
      // Determine plan name from the PayPal Plan ID
      let mappedPlan: "free" | "essential" | "business" | "enterprise" = "free";
      if (paypalPlanId && PAYPAL_PLAN_MAP[paypalPlanId]) {
        mappedPlan = PAYPAL_PLAN_MAP[paypalPlanId];
      } else if (planName) {
        const lowerName = planName.toLowerCase();
        if (lowerName.includes("enterprise") || lowerName.includes("max")) mappedPlan = "enterprise";
        else if (lowerName.includes("business") || lowerName.includes("pro")) mappedPlan = "business";
        else if (lowerName.includes("essential") || lowerName.includes("starter")) mappedPlan = "essential";
      }

      const subId = subscriptionId || `sub_${Date.now()}`;
      const renewalDate = nextBillingDate || new Date(Date.now() + 30 * 24 * 60 * 60 * 1000).toISOString().split("T")[0];
      
      db.subscriptions[subId] = {
        user_id: email.trim().toLowerCase(),
        paypal_subscription_id: subId,
        plan: mappedPlan,
        status: status || "ACTIVE",
        renewal_date: renewalDate
      };

      const normEmail = email.trim().toLowerCase();
      const limit = LIMITS_BY_PLAN[mappedPlan] || 2;
      
      const user = getOrCreateUser(db, normEmail);
      user.plan = mappedPlan;
      user.subscription_status = status || "ACTIVE";
      user.monthly_limit = limit;
      user.monthly_reviews_used = 0; // Reset count upon upgrade/purchase
      user.reset_date = renewalDate;

      db.users[normEmail] = user;
      writeDB(db);

      console.log(`[SUCCESS] Subscription ${subId} successfully logged for user ${normEmail}. Activated plan: ${mappedPlan}`);
      return res.json({ success: true, user });
    } catch (err: any) {
      console.error("Error activating subscription in DB:", err);
      return res.status(500).json({ error: err.message });
    }
  });

  // API - PayPal Webhook receiver
  app.post("/api/paypal/webhook", (req, res) => {
    try {
      const payload = req.body;
      const eventType = payload.event_type;
      console.log(`[PAYPAL WEBHOOK] Event received: ${eventType}`);

      const resource = payload.resource || {};
      const subscriptionId = resource.id;
      
      if (!subscriptionId) {
        return res.json({ status: "ignored", reason: "no subscription id found in event resource" });
      }

      const db = readDB();
      const existingSub = db.subscriptions[subscriptionId];

      if (
        eventType === "BILLING.SUBSCRIPTION.CANCELLED" || 
        eventType === "BILLING.SUBSCRIPTION.EXPIRED" ||
        eventType === "BILLING.SUBSCRIPTION.SUSPENDED" ||
        eventType === "BILLING.SUBSCRIPTION.PAYMENT.FAILED"
      ) {
        if (existingSub) {
          const userEmail = existingSub.user_id;
          existingSub.status = "CANCELLED";
          
          const user = db.users[userEmail];
          if (user) {
            user.plan = "free";
            user.subscription_status = "CANCELLED";
            user.monthly_limit = 2;
            console.log(`[DOWNGRADE] Downgraded user ${userEmail} to Free status because sub ${subscriptionId} cancelled/failed.`);
          }
          writeDB(db);
        } else {
          console.warn(`[WARNING] Webhook received cancellation for sub ${subscriptionId} but not registered in DB.`);
        }
      } else if (eventType === "BILLING.SUBSCRIPTION.ACTIVATED" || eventType === "BILLING.SUBSCRIPTION.CREATED") {
        const paypalPlanId = resource.plan_id;
        const mappedPlan = paypalPlanId ? (PAYPAL_PLAN_MAP[paypalPlanId] || "free") : "free";
        const subscriberEmail = resource.subscriber?.email_address || (existingSub ? existingSub.user_id : null);

        if (subscriberEmail) {
          const userEmail = subscriberEmail.trim().toLowerCase();
          const limit = LIMITS_BY_PLAN[mappedPlan] || 2;
          const renewalDate = resource.billing_info?.next_billing_time || new Date(Date.now() + 30 * 24 * 60 * 60 * 1000).toISOString().split("T")[0];

          db.subscriptions[subscriptionId] = {
            user_id: userEmail,
            paypal_subscription_id: subscriptionId,
            plan: mappedPlan,
            status: "ACTIVE",
            renewal_date: renewalDate
          };

          const user = getOrCreateUser(db, userEmail);
          user.plan = mappedPlan;
          user.subscription_status = "ACTIVE";
          user.monthly_limit = limit;
          user.reset_date = renewalDate.split("T")[0];
          
          writeDB(db);
          console.log(`[WEBHOOK ACTIVE] Updated sub status to ACTIVE for user ${userEmail}: plan ${mappedPlan}`);
        }
      }

      return res.json({ status: "success", received: eventType });
    } catch (err: any) {
      console.error("PayPal Webhook handling error: ", err);
      return res.status(200).json({ error: err.message, status: "error-logged-safe" });
    }
  });

  // API - Get history for a user
  app.get("/api/history", (req, res) => {
    try {
      const email = (req.query.email as string || "").trim().toLowerCase();
      if (!email) {
        return res.status(400).json({ error: "Email query parameter is required." });
      }
      const db = readDB();
      
      const userContracts = Object.values(db.contracts || {}).filter(
        (c) => c.user_id === email
      );

      // Sort chronological newest first
      userContracts.sort(
        (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
      );

      const historyList = userContracts.map((contract) => {
        const analysis = (db.analyses || {})[contract.id];
        if (!analysis) return null;
        return {
          name: contract.filename,
          result: analysis.findings,
          date: new Date(contract.created_at).toLocaleDateString("en-US"),
          text: contract.text
        };
      }).filter((item) => item !== null);

      return res.json({ history: historyList });
    } catch (err: any) {
      console.error("Error fetching persistent history:", err);
      return res.status(500).json({ error: err.message });
    }
  });

  // API - Clear user history from database collections
  app.post("/api/history/clear", (req, res) => {
    try {
      const { email } = req.body;
      if (!email) {
        return res.status(400).json({ error: "Email is required to clear history." });
      }
      const normEmail = email.trim().toLowerCase();
      const db = readDB();
      
      const contractIdsToDelete: string[] = [];
      db.contracts = db.contracts || {};
      db.analyses = db.analyses || {};

      for (const [id, c] of Object.entries(db.contracts)) {
        if (c.user_id === normEmail) {
          contractIdsToDelete.push(id);
          delete db.contracts[id];
        }
      }

      for (const id of contractIdsToDelete) {
        delete db.analyses[id];
      }

      writeDB(db);
      return res.json({ success: true });
    } catch (err: any) {
      console.error("Error clearing database history:", err);
      return res.status(500).json({ error: err.message });
    }
  });

  // API - Analyze contract route
  app.post("/api/analyze", async (req, res) => {
    try {
      const { text, fileBase64, mimeType, email } = req.body;
      const userEmail = email || "sollyon.contact@gmail.com";

      // 1. Gating limits check
      const usageCheck = checkAndIncrementUsage(userEmail);
      if (!usageCheck.allowed) {
        return res.status(403).json({ 
          error: "Você atingiu o limite do seu plano. Faça upgrade para continuar.",
          limitReached: true
        });
      }

      const contents: any[] = [];

      if (fileBase64 && mimeType) {
        contents.push({
          inlineData: {
            mimeType: mimeType,
            data: fileBase64,
          },
        });
        contents.push(
          "Analyze this attached contract document and return a detailed evaluation by populating the requested JSON schema structure."
        );
      } else if (text && text.trim()) {
        contents.push(`CONTRATO TEXTO:\n${text}`);
        contents.push(
          "Analyze the text of the contract supplied above and return a detailed evaluation by populating the requested JSON schema structure."
        );
      } else {
        return res.status(400).json({ error: "Please provide either the contract text or an associated file for analysis." });
      }

      const client = getGeminiClient();
      const response = await withRetry(() => client.models.generateContent({
        model: "gemini-3.5-flash",
        contents: contents,
        config: {
          systemInstruction: "You are a senior LegalTech contracts AI expert. Analyze the supplied contract. Respond in the same language as the provided contract (for example, if the contract is written in Portuguese, provide all summaries, titles, risks, suggestions, reasons, messages, and clauses in Portuguese). Be highly rigorous in your risk identification. Follow these specific rules when writing responses:\n" +
            "1. Be extremely useful & actionable. For every problematic clause, formulate explanations following this pattern: 'The risk is X because Y. The potential financial impact is Z. The best recommended action is W.'\n" +
            "2. Make realistic financial impact estimates. If a contract clause imposes heavy unilateral fines, estimate the percentage of overall contract value or actual potential cost as a logical monetary projection.\n" +
            "3. Draft high-quality alternative clauses that are fair, bilateral, and professional (suitable for copying directly into a real addendum).\n" +
            "4. Provide realistic, polite negotiation messages to write to the counterparty, stating objective reasons to balance the terms.\n" +
            "5. Carefully compute the sub-scores for health_breakdown based on the actual clauses: 'protection' (how well the interests of the user are protected), 'balance' (reciprocity of obligations), 'clarity' (readability/lack of ambiguous terminology), and 'financial_risk' (exposure to uncapped liabilities or unbalanced penalties).\n" +
            "6. In 'improved_contract_text', reconstruct the entire contract text from beginning to end with perfect professional formatting. Replace all objectionable and abusive clauses with the suggested balanced, bilateral ones and insert missing safety clauses seamlessly while preserving the original parties, goals, and legal intent.",
          responseMimeType: "application/json",
          responseSchema: AnalysisSchema as any,
        },
      }));

      const responseText = response.text;
      if (!responseText) {
        throw new Error("Unable to retrieve response content from Gemini model.");
      }

      const parsedJSON = JSON.parse(responseText);

      try {
        const db = readDB();
        const contractId = `contract_${Date.now()}`;
        const contractFilename = req.body.filename || req.body.name || (parsedJSON.type ? `Contrato de ${parsedJSON.type}` : "Contrato Importado");
        
        db.contracts[contractId] = {
          id: contractId,
          user_id: userEmail.trim().toLowerCase(),
          filename: contractFilename,
          text: text || "Análise de Documento Digitalizado",
          created_at: new Date().toISOString()
        };

        db.analyses[contractId] = {
          contract_id: contractId,
          risk_score: parsedJSON.score || 0,
          findings: parsedJSON,
          recommendations: parsedJSON.summary || "",
          created_at: new Date().toISOString()
        };

        writeDB(db);
      } catch (dbErr) {
        console.error("Failed to persist contract analysis to database collections:", dbErr);
      }

      return res.json(parsedJSON);
    } catch (err: any) {
      console.error("Error analyzing contract:", err);
      return res.status(500).json({ 
        error: err.message || "An error occurred while running AI analysis. Please verify your settings and key configure." 
      });
    }
  });

  // API - Compare contracts route
  app.post("/api/compare", async (req, res) => {
    try {
      const { textA, fileA, textB, fileB, mode, contractText, question, clauseText, email } = req.body;
      const userEmail = email || "sollyon.contact@gmail.com";

      // Handle interactive Q&A mode (Free & above)
      if (mode === "qa_query") {
        if (!contractText || !question) {
          return res.status(400).json({ error: "Missing contractText or question for Q&A query analysis." });
        }
        const client = getGeminiClient();
        const response = await withRetry(() => client.models.generateContent({
          model: "gemini-3.5-flash",
          contents: [
            `CONTRATO JURÍDICO:\n${contractText}\n\nDÚVIDA DO USUÁRIO:\n${question}`
          ],
          config: {
            systemInstruction: "You are an elite LegalTech contracts AI assistant. Answer the user's specific inquiry regarding the provided contract text. Respond with premium legal expertise, objective criteria, precision, and in a friendly conversational style. If the user's contract text is in Portuguese, formulate your final answer in Portuguese.",
          }
        }));
        const responseText = response.text || "Nenhuma esclarecimento pôde ser formulado para esta pergunta.";
        return res.json({ answer: responseText });
      }

      // Handle sandbox clause audit mode (requires Business/Pro or Enterprise)
      if (mode === "sandbox_clause_audit") {
        if (!clauseText || !clauseText.trim()) {
          return res.status(400).json({ error: "Missing clauseText for isolated sandbox analysis." });
        }

        const db = readDB();
        const user = getOrCreateUser(db, userEmail);
        if (user.plan !== "business" && user.plan !== "enterprise") {
          return res.status(403).json({ error: "Este recurso de Sandbox requer a assinatura Business ou Enterprise." });
        }

        const client = getGeminiClient();
        const response = await withRetry(() => client.models.generateContent({
          model: "gemini-3.5-flash",
          contents: [
            `CLÁUSULA AVULSA PARA AUDITORIA:\n"${clauseText}"`
          ],
          config: {
            systemInstruction: "You are an elite LegalTech auditor. Analyze this lone contract clause under balance, risk, and reciprocity rules. You MUST return a JSON structure with exactly these keys:\n" +
              "\"nivel\": either \"High\" or \"Low\" representing risk level,\n" +
              "\"risco\": detailed risk explanation of why the phrasing is unbalanced or hazardous under standard business contracts,\n" +
              "\"sugestao\": fair, bidirectional alternative clause suggestion.",
            responseMimeType: "application/json",
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                nivel: { type: Type.STRING },
                risco: { type: Type.STRING },
                sugestao: { type: Type.STRING }
              },
              required: ["nivel", "risco", "sugestao"]
            } as any
          }
        }));
        const responseText = response.text;
        if (!responseText) {
          throw new Error("Unable to retrieve response content from sandbox audit.");
        }
        const parsed = JSON.parse(responseText);
        return res.json(parsed);
      }

      // Default: side-by-side comparison mode (Advanced - requires Business or Enterprise)
      const db = readDB();
      const user = getOrCreateUser(db, userEmail);
      if (user.plan !== "business" && user.plan !== "enterprise") {
        return res.status(403).json({ error: "A comparação de contratos está disponível apenas para membros Business ou Enterprise." });
      }

      // Gating comparison limits
      const usageCheck = checkAndIncrementUsage(userEmail);
      if (!usageCheck.allowed) {
        return res.status(403).json({ 
          error: "Você atingiu o limite do seu plano. Faça upgrade para continuar.",
          limitReached: true
        });
      }

      const contents: any[] = [];

      // Add Contrato A
      if (fileA && fileA.fileBase64 && fileA.mimeType) {
        contents.push("CONTRATO A (Documento Anexo):");
        contents.push({
          inlineData: {
            mimeType: fileA.mimeType,
            data: fileA.fileBase64,
          },
        });
      } else if (textA && textA.trim()) {
        contents.push(`CONTRATO A (Texto):\n${textA}`);
      } else {
        return res.status(400).json({ error: "Contract A is missing for the side-by-side comparison." });
      }

      // Add Contrato B
      if (fileB && fileB.fileBase64 && fileB.mimeType) {
        contents.push("CONTRATO B (Documento Anexo):");
        contents.push({
          inlineData: {
            mimeType: fileB.mimeType,
            data: fileB.fileBase64,
          },
        });
      } else if (textB && textB.trim()) {
        contents.push(`CONTRATO B (Texto):\n${textB}`);
      } else {
        return res.status(400).json({ error: "Contract B is missing for the side-by-side comparison." });
      }

      contents.push(
        "Compare Contract A and Contract B thoroughly point-by-point. Populate all fields specified in the JSON schema."
      );

      const client = getGeminiClient();
      const response = await withRetry(() => client.models.generateContent({
        model: "gemini-3.5-flash",
        contents: contents,
        config: {
          systemInstruction: "You are a senior contracts expert legal counsel. Compare Contract A and Contract B thoroughly, populating all fields of the requested JSON schema. All explanations and recommended strategies must be presented in English.",
          responseMimeType: "application/json",
          responseSchema: ComparisonSchema as any,
        },
      }));

      const responseText = response.text;
      if (!responseText) {
        throw new Error("Unable to retrieve response content from Gemini model.");
      }

      const parsedJSON = JSON.parse(responseText);
      return res.json(parsedJSON);
    } catch (err: any) {
      console.error("Error comparing contracts:", err);
      return res.status(500).json({ 
        error: err.message || "An error occurred while executing the AI comparison process." 
      });
    }
  });

  // Serve static assets in production, otherwise Vite dev middleware
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  // Bound to port 3000 as mandated by system architecture
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on port ${PORT} in ${process.env.NODE_ENV || "development"} mode`);
  });
}

startServer().catch((err) => {
  console.error("Internal Server Error on boot:", err);
});

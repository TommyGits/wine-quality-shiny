library(shiny)
library(ggplot2)
library(randomForest)

wine_path <- "winequality-red.csv"

if (!file.exists(wine_path)) {
  stop("Could not find winequality-red.csv. Put it in the same folder as app.R.")
}

wine_source <- read.csv(wine_path, sep = ";", check.names = FALSE)
wine_clean <- unique(wine_source)
names(wine_clean) <- make.names(names(wine_clean), unique = TRUE)
predictors <- setdiff(names(wine_clean), "quality")

wine_theme <- "
  body { background: #f7f5f2; color: #263238; }
  .navbar { background: #35252b !important; border: 0; }
  .navbar-brand, .navbar-nav > li > a { color: #fff !important; }
  .navbar-nav > .active > a, .navbar-nav > .active > a:hover { background: #70404c !important; }
  .hero { padding: 28px 32px; margin: 4px 0 24px; border-radius: 18px;
          background: linear-gradient(120deg, #3d2830, #774655); color: #fff; }
  .hero h1 { margin-top: 0; font-weight: 700; }
  .hero p { color: #f0e8e8; font-size: 16px; max-width: 900px; }
  .metric { background: #fff; border: 1px solid #e8e2de; border-radius: 14px;
            padding: 18px 20px; min-height: 102px; margin-bottom: 16px;
            box-shadow: 0 3px 14px rgba(44,30,34,.04); }
  .metric-label { color: #74686a; font-size: 12px; text-transform: uppercase;
                  letter-spacing: .08em; }
  .metric-value { color: #492f38; font-size: 27px; font-weight: 700; margin-top: 5px; }
  .panel-card { background: #fff; border: 1px solid #e8e2de; border-radius: 14px;
                padding: 20px; margin-bottom: 18px; }
  .panel-card h3, .panel-card h4 { margin-top: 0; color: #492f38; }
  .step-number { display: inline-block; color: #fff; background: #8b4c5b;
                 border-radius: 50%; width: 26px; height: 26px; line-height: 26px;
                 text-align: center; font-weight: 700; margin-right: 8px; }
  .math-block { background: #f7f3f1; border-left: 4px solid #9a5967; padding: 12px 16px;
                border-radius: 6px; overflow-x: auto; }
  .sidebar { background: #fff; }
  a { color: #874758; }
  .small-note { color: #74686a; font-size: 13px; }
"

metric_card <- function(label, value) {
  div(class = "metric", div(class = "metric-label", label),
      div(class = "metric-value", value))
}

ui <- fluidPage(
  tags$head(tags$style(HTML(wine_theme))),
  titlePanel(title = "Wine Quality Lab", windowTitle = "Wine Quality Lab"),
  tabsetPanel(
        id = "main_tabs",
        tabPanel(
          title = "Overview",
          h3("Red Wine Quality"),
          p("Predict the wine tasters’ quality score from 11 chemical measurements using Random Forest Regression."),
          fluidRow(
            column(3, uiOutput("overview_rows")),
            column(3, uiOutput("overview_features")),
            column(3, uiOutput("overview_missing")),
            column(3, uiOutput("overview_duplicates"))
          ),
          fluidRow(
            column(6, h4("Quality scores"), plotOutput("quality_distribution", height = "280px")),
            column(6,
                   h4("Data"),
                   p("UCI red-wine data: 1,599 rows. Cleaning removed 240 duplicate rows; 1,359 remain, with no missing values."),
                   p(HTML(paste0('<a href="https://archive.ics.uci.edu/dataset/186/wine+quality" target="_blank">UCI source</a> &nbsp;|&nbsp; ',
                                 '<a href="https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009" target="_blank">Kaggle listing</a>'))))
          )
        ),
        tabPanel(
          title = "Explore",
          sidebarLayout(
            sidebarPanel(
              selectInput("feature", "Feature to explore",
                          choices = setNames(predictors, gsub("\\.", " ", predictors)), selected = "alcohol"),
              width = 3
            ),
            mainPanel(
              p("Compare a chemical measurement with wine quality."),
              plotOutput("feature_plot", height = "350px"),
              h4("Quality score counts"), tableOutput("quality_table")
            )
          )
        ),
        tabPanel(
          title = "Results",
          sidebarLayout(
            sidebarPanel(
              h4("Model controls"),
              sliderInput("ntree", "Number of trees", min = 50, max = 500, value = 200, step = 50),
              sliderInput("mtry", "Variables at each split (mtry)",
                          min = 1, max = length(predictors), value = max(1, floor(length(predictors) / 3)), step = 1),
              sliderInput("nodesize", "Minimum leaf size", min = 1, max = 20, value = 5, step = 1),
              sliderInput("train_percent", "Training data (%)", min = 60, max = 85, value = 80, step = 5),
              numericInput("seed", "Random seed", value = 42, min = 1, max = 999999, step = 1),
              p(class = "small-note", "Changing a control refits the model."),
              width = 3
            ),
            mainPanel(
              fluidRow(
                column(4, uiOutput("rmse_card")),
                column(4, uiOutput("mae_card")),
                column(4, uiOutput("r2_card"))
              ),
              h4("Predicted vs. observed"), plotOutput("predicted_plot", height = "300px"),
              fluidRow(
                column(6, h4("Variable importance"), plotOutput("importance_plot", height = "280px")),
                column(6, h4("Prediction errors"), plotOutput("residual_plot", height = "280px"))
              ),
              p(class = "small-note", "Metrics use held-out test data. Importance does not show causation.")
            )
          ),
          value = "Results"
        ),
        tabPanel(
          title = "Method",
          p("Random Forest Regression suits a numeric target and can model nonlinear relationships. Each tree uses a bootstrap sample and a random subset of variables at each split."),
          p("A split is chosen to minimize within-group residual sum of squares (RSS):"),
          div(class = "math-block",
              tags$code("RSS(S) = sum (y_i - mean(y in S))^2"), br(),
              tags$code("RSS_split = RSS(left) + RSS(right)")),
          p("Each tree predicts its leaf’s mean score; the forest averages B tree predictions:"),
          div(class = "math-block", tags$code("Prediction(x) = [T_1(x) + ... + T_B(x)] / B")),
          p("On held-out test rows: RMSE = sqrt(mean(error^2)); MAE = mean(abs(error)); R-squared = 1 - RSS/TSS.")
        )
      )
)

server <- function(input, output, session) {
  output$overview_rows <- renderUI(metric_card("Unique records used", format(nrow(wine_clean), big.mark = ",")))
  output$overview_features <- renderUI(metric_card("Chemical predictors", length(predictors)))
  output$overview_missing <- renderUI(metric_card("Missing values", sum(is.na(wine_source))))
  output$overview_duplicates <- renderUI(metric_card("Exact duplicate rows removed", nrow(wine_source) - nrow(wine_clean)))

  output$quality_distribution <- renderPlot({
    ggplot(wine_clean, aes(x = factor(quality))) +
      geom_bar(fill = "#9a5967", width = 0.72) +
      labs(title = "Quality scores in the cleaned data", x = "Quality score", y = "Number of wines") +
      theme_minimal(base_size = 13) +
      theme(plot.title = element_text(face = "bold", color = "#492f38"), panel.grid.minor = element_blank())
  })

  output$feature_plot <- renderPlot({
    req(input$feature)
    label <- gsub("\\.", " ", input$feature)
    ggplot(wine_clean, aes(x = .data[[input$feature]], y = quality)) +
      geom_jitter(width = 0, height = 0.08, alpha = 0.35, color = "#754452") +
      geom_smooth(method = "loess", formula = y ~ x, se = TRUE, color = "#c1785e", linewidth = 1) +
      labs(title = paste(label, "and quality"), x = label, y = "Quality score") +
      theme_minimal(base_size = 13) + theme(panel.grid.minor = element_blank())
  })

  output$quality_table <- renderTable({
    counts <- as.data.frame(table(quality = wine_clean$quality))
    names(counts) <- c("Quality score", "Wines")
    counts
  }, striped = TRUE, bordered = FALSE, spacing = "s")

  fitted_model <- reactive({
    req(input$ntree, input$mtry, input$nodesize, input$train_percent, input$seed)
    n <- nrow(wine_clean)
    set.seed(as.integer(input$seed))
    train_n <- floor(n * input$train_percent / 100)
    train_rows <- sample(seq_len(n), size = train_n, replace = FALSE)
    train_data <- wine_clean[train_rows, , drop = FALSE]
    test_data <- wine_clean[-train_rows, , drop = FALSE]

    set.seed(as.integer(input$seed))
    model <- randomForest(
      x = train_data[, predictors, drop = FALSE],
      y = train_data$quality,
      ntree = as.integer(input$ntree),
      mtry = as.integer(input$mtry),
      nodesize = as.integer(input$nodesize),
      importance = TRUE
    )
    prediction <- as.numeric(predict(model, newdata = test_data[, predictors, drop = FALSE]))
    observed <- test_data$quality
    rmse <- sqrt(mean((observed - prediction)^2))
    mae <- mean(abs(observed - prediction))
    r2 <- 1 - sum((observed - prediction)^2) / sum((observed - mean(observed))^2)

    list(model = model, test = test_data, predicted = prediction,
         rmse = rmse, mae = mae, r2 = r2,
         ntree = input$ntree, mtry = input$mtry, nodesize = input$nodesize,
         train_n = train_n, test_n = n - train_n)
  })

  output$rmse_card <- renderUI(metric_card("Test RMSE (score points)", sprintf("%.3f", fitted_model()$rmse)))
  output$mae_card <- renderUI(metric_card("Test MAE (score points)", sprintf("%.3f", fitted_model()$mae)))
  output$r2_card <- renderUI(metric_card("Test R-squared", sprintf("%.3f", fitted_model()$r2)))

  output$predicted_plot <- renderPlot({
    fit <- fitted_model()
    plot_data <- data.frame(Observed = fit$test$quality, Predicted = fit$predicted)
    ggplot(plot_data, aes(x = Observed, y = Predicted)) +
      geom_point(alpha = 0.55, color = "#754452", position = position_jitter(width = 0.08, height = 0.08)) +
      geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "#c1785e", linewidth = 1) +
      scale_x_continuous(breaks = sort(unique(wine_clean$quality))) +
      scale_y_continuous(breaks = sort(unique(wine_clean$quality))) +
      labs(subtitle = paste(fit$train_n, "training rows |", fit$test_n, "test rows"),
           x = "Observed quality", y = "Predicted quality") +
      theme_minimal(base_size = 13) + theme(panel.grid.minor = element_blank())
  })

  output$importance_plot <- renderPlot({
    fit <- fitted_model()
    imp <- importance(fit$model, type = 1)
    imp_data <- data.frame(Feature = rownames(imp), Importance = imp[, 1], row.names = NULL)
    imp_data <- imp_data[order(imp_data$Importance), ]
    imp_data$Feature <- factor(gsub("\\.", " ", imp_data$Feature), levels = gsub("\\.", " ", imp_data$Feature))
    ggplot(imp_data, aes(x = Importance, y = Feature)) +
      geom_col(fill = "#9a5967", width = 0.72) +
      labs(x = "Increase in prediction error when permuted", y = NULL) +
      theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank())
  })

  output$residual_plot <- renderPlot({
    fit <- fitted_model()
    residual_data <- data.frame(Predicted = fit$predicted, Residual = fit$test$quality - fit$predicted)
    ggplot(residual_data, aes(x = Predicted, y = Residual)) +
      geom_hline(yintercept = 0, linetype = "dashed", color = "#c1785e") +
      geom_point(alpha = 0.5, color = "#754452") +
      labs(x = "Predicted quality", y = "Observed - predicted") +
      theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank())
  })
}

shinyApp(ui = ui, server = server)
